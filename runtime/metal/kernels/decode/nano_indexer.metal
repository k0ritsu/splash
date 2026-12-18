#include "metal/kernels/common/nano_layout.h"
#include <metal_stdlib>
using namespace metal;
#pragma clang fp reassociate(off)
#pragma clang fp contract(off)

namespace nano_index {
// With an upward power-of-two scale covering peak / 448, E4M3FN's
// smallest step is scale * 2^-9. Keep the dequantized value in BF16.
inline bfloat round_fp8(float v, float peak) {
  int p, e;
  const float m = frexp(peak, p);
  frexp(v, e);
  const int step = max(e - 4, p - 18 + int(m > .875f));
  return bfloat(ldexp(rint(ldexp(v, -step)), step));
}

inline float row_mean(float sum, threadgroup float *parts, uint sg, uint lane) {
  sum = simd_sum(sum);
  if (!lane) parts[sg] = sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return precise::divide(simd_sum(lane < 8 ? parts[lane] : 0.f), 3072.f);
}
} // namespace nano_index

// One 256-thread group per row. Save the normal attention input in the
// unused part of the activation row while wq_b reads the normalized input.
kernel void nano_index_input(device bfloat *x, device const float *weight, device const float *bias,
                             uint3 tile [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                             uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  x += tile.z * nano_layout::activation;
  threadgroup float sums[8], squares[8];
  float sum = 0;
  for (uint i = tid; i < 3072; i += 256) sum += float(x[i]);
  const float mean = nano_index::row_mean(sum, sums, sg, lane);
  float variance = 0;
  for (uint i = tid; i < 3072; i += 256) {
    const float d = float(x[i]) - mean;
    variance = fma(d, d, variance);
  }
  variance = nano_index::row_mean(variance, squares, sg, lane);
  const float inv = precise::divide(1.f, precise::sqrt(variance + 1e-6f));
  for (uint i = tid; i < 3072; i += 256) {
    const float v = float(x[i]);
    const float q = float(bfloat(fma((v - mean) * inv, weight[i], bias[i])));
    x[3072 + i] = nano_index::round_fp8(v, simd_max(abs(v)));
    x[i] = nano_index::round_fp8(q, simd_max(abs(q)));
  }
}

// Projection row: Q[4][128], K[128], weights[4]. The five heads each
// share one FP8 scale across all 128 values, unlike wq_b's 32-wide blocks.
kernel void nano_index_prepare(device const float *projection, device const float4 *weight,
                               device const float4 *bias, device const uint *position,
                               device bfloat4 *queries, device bfloat4 *keys, device float *weights,
                               device bfloat4 *x, uint3 tile [[threadgroup_position_in_grid]],
                               uint lane [[thread_index_in_simdgroup]]) {
  const uint row = tile.z, head = tile.x;
  projection += row * nano_layout::projection;
  float4 v = float4(bfloat4(reinterpret_cast<device const float4 *>(projection)[head * 32 + lane]));
  device bfloat4 *dst;
  if (head == 4) {
    const float mean = simd_sum(dot(v, float4(1))) / 128.f;
    v -= mean;
    const float variance = simd_sum(dot(v, v)) / 128.f;
    const float inv = precise::divide(1.f, precise::sqrt(variance + 1e-6f));
    v = float4(bfloat4(fma(v * inv, weight[lane], bias[lane])));
    dst = keys + (position[0] + row) * 32;
  } else {
    dst = queries + (row * 4 + head) * 32;
    // Q already includes its quantization scale. Only 1/sqrt(128 * 4)
    // remains on the signed coefficient multiplying ReLU(Q dot K).
    if (!lane) weights[row * 4 + head] = projection[640 + head] * 0.04419417382415922f;
  }
  const float peak = max(1e-10f, simd_max(max(max(abs(v.x), abs(v.y)), max(abs(v.z), abs(v.w)))));
  bfloat4 rounded;
  for (uint i = 0; i < 4; ++i) rounded[i] = nano_index::round_fp8(v[i], peak);
  dst[lane] = rounded;

  x += row * (nano_layout::activation / 4);
  for (uint i = head * 32 + lane; i < 768; i += 5 * 32) x[i] = x[768 + i];
}
