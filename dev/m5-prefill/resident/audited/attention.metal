// Experimental only. One SIMD group per token covers all 16 MQA heads.
// See the BaseRT paper, section 3, for the two MPP products around online softmax.
#include "metal/kernels/common/nano_layout.h"
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

kernel void nano_pack_kv(device const float4 *cache, device const uint *position, device bfloat4 *packed,
                         uint i [[thread_position_in_grid]]) {
  const uint row = i / 128, end = position[0] + position[1];
  if (row >= ((end + 63) & ~63u))
    return;
  packed[i] = row < end ? bfloat4(cache[i]) : bfloat4(0);
}

kernel void nano_attention_fused(device const float4 *x, device bfloat *cache, device const uint *position,
                                 device bfloat *out, uint3 tile [[threadgroup_position_in_grid]],
                                 uint lane [[thread_index_in_simdgroup]]) {
  const uint count = position[0] + tile.z + 1;
  x += tile.z * (nano_layout::projection / 4);
  out += tile.z * nano_layout::activation;
  threadgroup bfloat4 query[1024];
  threadgroup float scores[16 * 64], result[16 * 256];
  threadgroup bfloat prob[16 * 64];
  threadgroup float maximum[16], total[16], correction[16];
  for (uint i = lane; i < 1024; i += 32)
    query[i] = bfloat4(x[i]);
  if (lane < 16) {
    maximum[lane] = -INFINITY;
    total[lane] = 0;
  }
  using Shape = dextents<int, 2>;
  using T = tensor<threadgroup bfloat, Shape, tensor_inline>;
  using W = tensor<device bfloat, Shape, tensor_inline>;
  using Y = tensor<threadgroup float, Shape, tensor_inline>;
  T q(reinterpret_cast<threadgroup bfloat *>(query), Shape{256, 16});
  Y s(scores, Shape{64, 16}), y(result, Shape{256, 16});
  T p(prob, Shape{64, 16});
  constexpr auto mode = matmul2d_descriptor::mode::multiply;
  matmul2d<matmul2d_descriptor(16, 64, 256, false, true, false, mode), execution_simdgroup> qk;
  matmul2d<matmul2d_descriptor(16, 32, 64, false, false, false, matmul2d_descriptor::mode::multiply_accumulate),
           execution_simdgroup>
      pv;
  // Metal cooperative tensors cannot be array elements. Name one
  // accumulator per 32 value channels and keep it across key blocks.
#define INIT(c)                                                                                                        \
  auto c = pv.get_destination_cooperative_tensor<T, W, float>();                                                       \
  for (ushort j = 0; j < c.get_capacity(); ++j)                                                                        \
  c[j] = 0
  INIT(c0);
  INIT(c1);
  INIT(c2);
  INIT(c3);
  INIT(c4);
  INIT(c5);
  INIT(c6);
  INIT(c7);
#undef INIT
  constexpr float scale = M_LOG2E_F / 16.f;
  for (uint start = 0; start < count; start += 64) {
    W keys(cache + start * 512, Shape{256, 64}, array<int, 2>{1, 512});
    W values(cache + start * 512 + 256, Shape{256, 64}, array<int, 2>{1, 512});
    simdgroup_barrier(mem_flags::mem_threadgroup);
    auto lhs = q.slice<256, 16>(0, 0);
    auto rhs = keys.slice<256, 64>(0, 0);
    auto dst = s.slice<64, 16>(0, 0);
    qk.run(lhs, rhs, dst);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    if (lane < 16) {
      uint off = lane * 64;
      float m = maximum[lane];
      for (uint t = 0; t < 64; t++)
        if (start + t < count)
          m = max(m, scores[off + t]);
      float r = start ? fast::exp2((maximum[lane] - m) * scale) : 0.f;
      maximum[lane] = m;
      correction[lane] = r;
      float2 sums[4] = {};
      for (uint t = 0; t < 64; t++) {
        float a = start + t < count ? fast::exp2((scores[off + t] - m) * scale) : 0.f;
        prob[off + t] = bfloat(a);
        sums[(t / 2) % 4][t % 2] += a;
      }
      float4 parts;
      for (uint t = 0; t < 4; t++)
        parts[t] = sums[t].x + sums[t].y;
      total[lane] = total[lane] * r + ((parts.x + parts.y) + (parts.z + parts.w));
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
#define ACCUMULATE(c, i)                                                                                               \
  {                                                                                                                    \
    for (ushort j = 0; j < c.get_capacity(); ++j)                                                                      \
      c[j] *= correction[c.get_multidimensional_index(j)[1]];                                                          \
    auto a = p.slice<64, 16>(0, 0);                                                                                    \
    auto b = values.slice<32, 64>(i * 32, 0);                                                                          \
    pv.run(a, b, c);                                                                                                   \
  }
    ACCUMULATE(c0, 0)
    ACCUMULATE(c1, 1) ACCUMULATE(c2, 2) ACCUMULATE(c3, 3) ACCUMULATE(c4, 4) ACCUMULATE(c5, 5) ACCUMULATE(c6, 6)
        ACCUMULATE(c7, 7)
#undef ACCUMULATE
  }
#define STORE(c, i)                                                                                                    \
  {                                                                                                                    \
    auto dest = y.slice<32, 16>(i * 32, 0);                                                                            \
    c.store(dest);                                                                                                     \
  }
  STORE(c0, 0)
  STORE(c1, 1) STORE(c2, 2) STORE(c3, 3) STORE(c4, 4) STORE(c5, 5) STORE(c6, 6) STORE(c7, 7)
#undef STORE
      simdgroup_barrier(mem_flags::mem_threadgroup);
  for (uint i = lane; i < 4096; i += 32) {
    float v = float(bfloat(precise::divide(result[i], total[i / 256])));
    int peak, e;
    float m = frexp(simd_max(abs(v)), peak);
    frexp(v, e);
    int step = max(e - 4, peak - 18 + int(m > .875f));
    out[i] = bfloat(ldexp(rint(ldexp(v, -step)), step));
  }
}
