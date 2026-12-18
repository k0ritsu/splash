#include <metal_stdlib>
#include "metal/abi/QuantTables.h"
using namespace metal;
#pragma clang fp reassociate(off)
#pragma clang fp contract(off)

// Preserve both parts of the sum when cancellation crosses a BF16 boundary.
inline void add_pair(thread float2 &s, float x) {
  float y = s.x + x;
  float b = y - s.x;
  s.y += (s.x - (y - b)) + (x - b);
  s.x = y;
}

// A SIMD group inspects 32 W2 outputs. For each selected channel all lanes
// cooperate on one dot product. The device input remains frozen across trials.
kernel void refine(device const bfloat *x, device const uchar *bank, device const uint *ids,
                   device float *y,
#ifndef IN_PLACE
                   device float *result,
#endif
                   constant uint &band [[buffer(5)]],
                   uint i [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  const uint route = i / 768, base = i & ~31u;
  const uint src = (route / 10) * 40960 + (route % 10) * 768 + i % 768;
  const float value = y[src];
  const int bits = int(as_type<uint>(value) & 65535);
  // Codes 124 and 126 add an absolute tolerance for cancellation.
  const float midpoint = as_type<float>((as_type<uint>(value) & 0xffff0000u) | 32768u);
  const bool selected = band < 100 ? uint(abs(bits - 32768)) <= band
                                   : abs(bits - 32768) <= 4 || abs(value - midpoint) <=
                                         (band == 124 ? 0x1p-24f : 0x1p-26f);
  uint mask = simd_sum(selected ? 1u << lane : 0u);
  float out = value;
  while (mask) {
    const uint owner = ctz(mask), col = base % 768 + owner;
    mask &= mask - 1;
    auto w = bank + ids[route] * (768 * 128 * 17);
    auto scales = w + 768 * 2048 + col * 128;
    w += col * 2048;
    float2 s = 0;
    for (uint j = 0; j < 128; ++j) {
      const uint q = (w[j * 16 + lane / 2] >> (4 * (lane & 1))) & 15;
      const float scale = as_type<float>((uint(scales[j]) - 1u) << 23);
      add_pair(s, float(x[route * 4096 + j * 32 + lane]) * (float(kFP4Values[q]) * scale));
    }
    for (uint step = 16; step; step >>= 1) {
      const float2 other = simd_shuffle_xor(s, step);
      add_pair(s, other.x);
      s.y += other.y;
    }
    if (lane == owner) out = s.x + s.y;
  }
#ifdef IN_PLACE
  if (selected) y[src] = out;
#else
  if (selected) result[i] = out;
#endif
}
