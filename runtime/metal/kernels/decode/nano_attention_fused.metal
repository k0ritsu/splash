#include "metal/kernels/common/nano_layout.h"
#include "metal/kernels/common/sgmatrix.h"

namespace nano_fused {
// Four lanes share an MMA row. Bits 0 and 3 select its column pair.
inline float row_max(float x) {
  x = max(x, simd_shuffle_xor(x, 1));
  return max(x, simd_shuffle_xor(x, 8));
}

inline float row_sum(float x) {
  x += simd_shuffle_xor(x, 1);
  return x + simd_shuffle_xor(x, 8);
}

// As in nano_graph::mx, round to BF16 before finding the shared MXFP8
// exponent. Each lane holds eight of the block's 32 consecutive channels.
__attribute__((always_inline)) inline void store_block(device bfloat4 *out, thread const float2 *y, float total) {
  float v[8], peak = 0;
#pragma unroll
  for (uint j = 0; j < 8; ++j) {
    v[j] = float(bfloat(precise::divide(y[j / 2][j % 2], total)));
    peak = max(peak, abs(v[j]));
  }
  int e;
  const float m = frexp(row_max(peak), e);
  const int floor_step = e - 18 + int(m > .875f);
#pragma unroll
  for (uint i = 0; i < 2; ++i) {
    bfloat4 result;
#pragma unroll
    for (uint j = 0; j < 4; ++j) {
      const float x = v[i * 4 + j];
      int a;
      frexp(x, a);
      const int step = max(a - 4, floor_step);
      result[j] = bfloat(ldexp(rint(ldexp(x, -step)), step));
    }
    out[i * 4] = result;
  }
}
} // namespace nano_fused

// Dispatch (2, 1, rows) groups of 32 after nano_kv. Eight heads of one
// token share a causal prefix, so neither the Q tile nor the mask has a
// partial row. Keep Q, online softmax and the full 8x256 output in registers.
kernel void nano_attention_fused(device const float4 *x, device const bfloat4 *cache,
                                 device const uint *position, device bfloat4 *out,
                                 device const uint *selected, uint3 tile [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  const auto l = sgmatrix::lane_map(lane);
  const uint head = tile.x * 8 + l.fm, visible = position[0] + tile.z + 1;
  const uint count = min(visible, 2048u);
  x += tile.z * (nano_layout::projection / 4) + head * 64 + l.fn;
  out += tile.z * (nano_layout::activation / 4) + head * 64 + l.fn / 2;

  // Interleave four 8-wide products within each 32 channels. The same
  // permutation on Q and K lets each lane read contiguous float4 keys.
  bfloat2 q[32];
#pragma unroll
  for (uint i = 0; i < 8; ++i) {
    const float4 a = x[i * 8], b = x[i * 8 + 1];
#pragma unroll
    for (uint j = 0; j < 4; ++j) q[i * 4 + j] = bfloat2(float2(a[j], b[j]));
  }

  constexpr float scale = M_LOG2E_F / 16.f;
  float maximum = -INFINITY, total = 0;
  float2 y[32] = {};
  for (uint start = 0; start < count; start += 64) {
    // Gather the same selected rows in both products. Clamp dense tail
    // loads before masking so a final partial tile never reads past KV.
    uint ka[8], kb[8], val[8];
#pragma unroll
    for (uint t = 0; t < 8; ++t) {
      const uint j = start + t * 8;
      ka[t] = visible > 2048 ? selected[tile.z * 2048 + j + l.fn] : min(j + l.fn, count - 1);
      kb[t] = visible > 2048 ? selected[tile.z * 2048 + j + l.fn + 1] : min(j + l.fn + 1, count - 1);
      val[t] = visible > 2048 ? selected[tile.z * 2048 + j + l.fm] : min(j + l.fm, count - 1);
    }
    float2 s[8] = {};
#pragma unroll
    for (uint i = 0; i < 8; ++i) {
#pragma unroll
      for (uint t = 0; t < 8; ++t) {
        const uint index = i * 8 + l.fm;
        const bfloat4 a = cache[ka[t] * 128 + index], b = cache[kb[t] * 128 + index];
#pragma unroll
        for (uint j = 0; j < 4; ++j)
          sgmatrix::mma_acc<bfloat>(s[t], q[i * 4 + j], bfloat2(a[j], b[j]));
      }
    }

    float next = maximum;
#pragma unroll
    for (uint t = 0; t < 8; ++t) {
      const uint key = start + t * 8 + l.fn;
      if (key >= count) s[t].x = -INFINITY;
      if (key + 1 >= count) s[t].y = -INFINITY;
      next = max(next, max(s[t].x, s[t].y));
    }
    next = nano_fused::row_max(next);
    const float correction = start ? fast::exp2((maximum - next) * scale) : 0.f;
    maximum = next;
    float2 sum = 0;
    bfloat2 weights[8];
#pragma unroll
    for (uint t = 0; t < 8; ++t) {
      const float2 p = fast::exp2((s[t] - maximum) * scale);
      sum += p;
      weights[t] = bfloat2(p);
    }
    total = total * correction + nano_fused::row_sum(sum.x + sum.y);

    // One pair of 8x8 accumulators consumes the two halves of each V
    // vector. Only the numerator uses the BF16-rounded probabilities.
#pragma unroll
    for (uint i = 0; i < 16; ++i) {
      float2 a = y[i * 2] * correction, b = y[i * 2 + 1] * correction;
#pragma unroll
      for (uint t = 0; t < 8; ++t) {
        const bfloat4 v = cache[val[t] * 128 + 64 + i * 4 + l.fn / 2];
        sgmatrix::mma_acc<bfloat>(a, weights[t], bfloat2(v.xy));
        sgmatrix::mma_acc<bfloat>(b, weights[t], bfloat2(v.zw));
      }
      y[i * 2] = a;
      y[i * 2 + 1] = b;
    }
  }

#pragma unroll
  for (uint i = 0; i < 8; ++i) nano_fused::store_block(out + i * 8, y + i * 4, total);
}
