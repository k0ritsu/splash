#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

using f4 = metal_fp4_e2m1_format;
using e4 = metal_fp8_e4m3_format;
using e5 = metal_fp8_e5m2_format;
using i4 = int4b_format;

template<class T, bool MX>
auto make_input(device uchar *p, device uchar *s, int k, int rows) {
    using E = dextents<int, 2>;
    if constexpr (MX) {
        using S = tensor_blockwise<tensor_plane_scales, device metal_fp8_ue8m0_format, 32>;
        using Mat = tensor<device T, E, tensor_inline, S>;
        return Mat(reinterpret_cast<typename Mat::data_handle_type>(p), E{k, rows}, S(s));
    } else {
        using Mat = tensor<device T, E, tensor_inline>;
        return Mat(reinterpret_cast<typename Mat::data_handle_type>(p), E{k, rows});
    }
}

// Input and weights both have unit stride along K. Exact tiles only.
kernel void bench(device uchar *x [[buffer(0)]], device uchar *w [[buffer(1)]],
                  device OUT *y [[buffer(2)]], constant int3 &dims [[buffer(3)]],
                  device uchar *xs [[buffer(4)]], device uchar *ws [[buffer(5)]],
                  uint2 g [[threadgroup_position_in_grid]]) {
    int m = g.y * TM, n = g.x * TN;
    auto a = make_input<LEFT, MXA>(x, xs, dims.z, dims.x);
    auto b = make_input<RIGHT, MXB>(w, ws, dims.z, dims.y);
    constexpr auto desc = matmul2d_descriptor(TM, TN, TK, false, true, RELAX,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<SG>> op;
    auto c = op.get_destination_cooperative_tensor<decltype(a.slice<TK, TM>(0,0)),
        decltype(b.slice<TK, TN>(0,0)), OUT>();
    #pragma unroll
    for (ushort i=0; i<c.get_capacity(); ++i) c[i] = 0;
    for (int k=0; k<dims.z; k+=TK) {
        auto lhs = a.slice<TK, TM>(k,m);
        auto rhs = b.slice<TK, TN>(k,n);
        op.run(lhs, rhs, c);
        threadgroup_barrier(mem_flags::mem_none);
    }
    #pragma unroll
    for (ushort i=0; i<c.get_capacity(); ++i) {
        if (!c.is_valid_element(i)) continue;
        auto ij = c.get_multidimensional_index(i);
        y[(m+ij[1])*dims.y + n+ij[0]] = c[i];
    }
}
