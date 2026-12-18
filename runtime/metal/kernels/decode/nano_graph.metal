#include <metal_stdlib>
using namespace metal;
#pragma clang fp reassociate(off)
#pragma clang fp contract(off)

// Reduce to |r| <= 1/512. Include the low part of exp(base) before
// rounding the final sum, since even one ulp can change a routing weight.
inline float exponential(float x, device const float2 *table) {
  if (abs(x) > 80.f) return precise::exp(x);
  const float base = rint(x * 256.f);
  const float2 e = table[int(base) + 20480];
  const float r = x - base / 256.f;
  const float tail = fma(r, fma(r, fma(r, 1.f / 24, 1.f / 6), .5f), 1.f);
  return e.x + fma(e.x, r * tail, e.y);
}
inline float logistic(float v, device const float2 *table) {
  return precise::divide(1.f, 1.f + exponential(-v, table));
}

// Inputs have already rounded to BF16. Each SIMD group owns a block.
inline bfloat mx(float v) {
  int peak, exponent;
  const float m = frexp(simd_max(abs(v)), peak);
  frexp(v, exponent);
  const int step = max(exponent - 4, peak - 18 + int(m > .875f));
  return bfloat(ldexp(rint(ldexp(v, -step)), step));
}

kernel void nano_latent(device const float *x, device bfloat *y, uint i [[thread_position_in_grid]]) {
  y[i] = mx(float(bfloat(x[i])));
}

// Keep one candidate per lane per round of the selection. Bias affects
// ranking only. Resolve ties by the lowest original expert index.
kernel void nano_route(device const float *x, device const float *bias, device uint *ids, device float *factors,
                       device const float2 *table, uint lane [[thread_index_in_simdgroup]]) {
  float scores[16], ranks[16], selected[10], total = 0;
  for (uint j = 0; j < 16; ++j) {
    scores[j] = logistic(x[j * 32 + lane], table);
    ranks[j] = scores[j] + bias[j * 32 + lane];
  }
  for (uint i = 0; i < 10; ++i) {
    uint best = 0;
    for (uint j = 1; j < 16; ++j)
      if (ranks[j] > ranks[best]) best = j;
    const float top = simd_max(ranks[best]);
    const uint id = simd_min(ranks[best] == top ? best * 32 + lane : 512u);
    selected[i] = simd_shuffle(scores[best], ushort(id % 32));
    total += selected[i];
    if (lane == id % 32) ranks[best] = -INFINITY;
    if (!lane) ids[i] = id;
  }
  if (lane < 10) factors[lane] = precise::divide(selected[lane], total) * 3.16f;
}
