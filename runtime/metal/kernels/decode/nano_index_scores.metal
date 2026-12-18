#include "metal/kernels/common/sgmatrix.h"

// One SIMD group scores eight queries against 32 keys. Interleave pairs of
// adjacent dimensions in both operands so K loads are contiguous within a key.
// Four heads contribute signed weights *after* separate rectification.
kernel void nano_index_scores(device const bfloat2 *q, device const bfloat2 *k, device const float4 *weights,
                              device const uint *position, device float2 *scores, constant uint &stride,
                              uint3 tile [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  const uint base = tile.x * 32, first = tile.z * 8, rows = position[1];
  const uint end = position[0] + min(first + 8, rows);
  if (end <= 2048 || base >= end) return;
  const auto l = sgmatrix::lane_map(lane);
  const uint row = first + l.fm, r = min(row, rows - 1);
  float2 sums[4] = {};
#pragma unroll
  for (uint h = 0; h < 4; ++h) {
    float2 dots[4] = {};
#pragma unroll
    for (uint j = 0; j < 8; ++j) {
      const uint a = (r * 4 + h) * 64 + j * 8 + l.fn;
      const bfloat2 x = q[a], y = q[a + 1];
#pragma unroll
      for (uint t = 0; t < 4; ++t) {
        const uint b = (base + t * 8 + l.fn) * 64 + j * 8 + l.fm;
        const bfloat2 u = k[b], v = k[b + 64];
        sgmatrix::mma_acc<bfloat>(dots[t], bfloat2(x.x, y.x), bfloat2(u.x, v.x));
        sgmatrix::mma_acc<bfloat>(dots[t], bfloat2(x.y, y.y), bfloat2(u.y, v.y));
      }
    }
#pragma unroll
    for (uint t = 0; t < 4; ++t) sums[t] += max(dots[t], 0.f) * weights[r][h];
  }
  // Selection reads only the visible prefix, even for an odd causal length.
  if (row < rows)
    for (uint t = 0; t < 4; ++t) scores[(row * stride + base + t * 8 + l.fn) / 2] = sums[t];
}

// A single query has four heads. Put them in the first four MMA rows,
// keeping the dimension order and the four signed additions of the batch path.
kernel void nano_index_decode(device const bfloat2 *q, device const bfloat2 *k, device const float4 *weights,
                              device const uint *position, device float2 *scores, constant uint &stride,
                              uint group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  const uint base = group * 16;
  if (base >= stride || base > position[0] || position[0] < 2048) return;
  const auto l = sgmatrix::lane_map(lane);
  float2 dots[2] = {};
#pragma unroll
  for (uint j = 0; j < 8; ++j) {
    const uint a = (l.fm % 4) * 64 + j * 8 + l.fn;
    const bfloat2 x = q[a], y = q[a + 1];
#pragma unroll
    for (uint t = 0; t < 2; ++t) {
      const uint b = (base + t * 8 + l.fn) * 64 + j * 8 + l.fm;
      const bfloat2 u = k[b], v = k[b + 64];
      sgmatrix::mma_acc<bfloat>(dots[t], bfloat2(x.x, y.x), bfloat2(u.x, v.x));
      sgmatrix::mma_acc<bfloat>(dots[t], bfloat2(x.y, y.y), bfloat2(u.y, v.y));
    }
  }
#pragma unroll
  for (uint t = 0; t < 2; ++t) {
    float2 sum = 0;
#pragma unroll
    for (uint h = 0; h < 4; ++h)
      sum += max(simd_shuffle(dots[t], ushort((lane & 9) + 2 * h)), 0.f) * weights[0][h];
    if (!l.fm) scores[(base + t * 8 + l.fn) / 2] = sum;
  }
}
