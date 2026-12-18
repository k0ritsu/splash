#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

constexpr constant int N = 768, K = 4096, TM = 16, TN = 32;

// One SIMD group per BF16 block. A separate dispatch lets all N tiles reuse X.
kernel void quantize(device const bfloat *x, device int8_t *codes, device float *scales,
                     uint i [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    float v = float(x[i]);
    float peak = simd_max(abs(v));
    float scale = peak > 0 ? peak / 127.f : 1.f;
    if (!lane) scales[i / 32] = scale;
    codes[i] = int8_t(clamp(rint(v / scale), -127.f, 127.f));
}

template<class T>
auto make_input(device uchar *p, int rows) {
    using E = dextents<int, 2>;
    using Mat = tensor<device T, E, tensor_inline>;
    return Mat(reinterpret_cast<typename Mat::data_handle_type>(p), E{K, rows});
}

// Unscaled integer controls accumulate the entire K chain in INT32. The
// scaled path resets the MPP accumulator every 32 elements and accumulates
// those partial products in FP32, with independent X and W block scales.
template<class A, class B, class C, int TK, bool Scaled>
inline void product(device uchar *x, device uchar *w, device float *y,
                    device const float *xs, device const float *ws, uint3 g, uint3 grid) {
    int m = (g.z * grid.y + g.y) * TM, n = g.x * TN;
    int expert = g.z;
    auto a = make_input<A>(x, grid.z * grid.y * TM);
    auto b = make_input<B>(w, grid.z * N);
    constexpr auto desc = matmul2d_descriptor(TM, TN, TK, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto c = op.template get_destination_cooperative_tensor<decltype(a.template slice<TK, TM>(0, 0)),
        decltype(b.template slice<TK, TN>(0, 0)), C>();
    float sum[TM * TN / 32] = {};
    #pragma unroll
    for (ushort i = 0; i < c.get_capacity(); ++i) c[i] = 0;
    for (int k = 0; k < K; k += TK) {
        auto lhs = a.template slice<TK, TM>(k, m);
        auto rhs = b.template slice<TK, TN>(k, expert * N + n);
        op.run(lhs, rhs, c);
        if constexpr (Scaled) {
            #pragma unroll
            for (ushort i = 0; i < c.get_capacity(); ++i) {
                if (!c.is_valid_element(i)) continue;
                auto ij = c.get_multidimensional_index(i);
                float sx = xs[(m + ij[1]) * (K / 32) + k / 32];
                float sw = ws[(expert * N + n + ij[0]) * (K / 32) + k / 32];
                sum[i] = fma(float(c[i]), sx * sw, sum[i]);
                c[i] = 0;
            }
        }
    }
    #pragma unroll
    for (ushort i = 0; i < c.get_capacity(); ++i) {
        if (!c.is_valid_element(i)) continue;
        auto ij = c.get_multidimensional_index(i);
        y[(m + ij[1]) * N + n + ij[0]] = Scaled ? sum[i] : float(c[i]);
    }
}

#define KERNEL(NAME, A, B, C, TK, SCALED) \
kernel void NAME(device uchar *x, device uchar *w, device float *y, \
                 device const float *xs, device const float *ws, \
                 uint3 g [[threadgroup_position_in_grid]], uint3 grid [[threadgroups_per_grid]]) { \
    product<A,B,C,TK,SCALED>(x,w,y,xs,ws,g,grid); \
}

KERNEL(bf16, bfloat, bfloat, float, 128, false)
KERNEL(bf16_k32, bfloat, bfloat, float, 32, false)
KERNEL(i8, int8_t, int8_t, int, 128, false)
KERNEL(i4, int8_t, int4b_format, int, 128, false)
KERNEL(i8_k32, int8_t, int8_t, int, 32, false)
KERNEL(i4_k32, int8_t, int4b_format, int, 32, false)
KERNEL(i8_scaled, int8_t, int8_t, int, 32, true)
KERNEL(i4_scaled, int8_t, int4b_format, int, 32, true)
