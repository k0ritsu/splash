#include "metal/kernels/common/nano_layout.h"
#include <metal_stdlib>
using namespace metal;
#pragma clang fp reassociate(off)
#pragma clang fp contract(off)

// Match the host expf reduction to 128 intervals per octave. A plain
// precise::exp can shift a router score by one ulp. Split the base and
// remainder so the final addition rounds only once at FP32 precision.
inline float exponential(float x, device const float2 *table) {
  if ((as_type<uint>(x) & 0x7fffffffu) > as_type<uint>(80.f)) return precise::exp(x);
  const float n = rint(x * (128.f / M_LN2_F));
  const float2 e = table[int(n) + 15000];
  const float r = fma(-n, 0.0054152123630046844f, x);
  const float low = n * 1.48801119e-11f;
  // Quadratic approximation on [-ln(2)/256, ln(2)/256]. The first
  // coefficient includes the linear term of the Chebyshev cubic.
  const float tail = fma(r, fma(r, .5f, 9.163914e-7f), low);
  const float prod = e.x * r;
  const float err = fma(e.x, r, -prod) + fma(e.x, tail, e.y * r);
  return e.x + (prod + (e.y + err));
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

kernel void nano_latent(device const float *x, device bfloat *y, device uint *ids,
                        uint3 tid [[thread_position_in_grid]], uint3 grid [[threadgroups_per_grid]]) {
  const uint i = tid.x, row = tid.z;
  x += row * nano_layout::projection;
  y += row * nano_layout::activation;
  y[i] = mx(float(bfloat(x[i])));
  if (grid.z == 1 || grid.z > nano_layout::rows || i >= nano_layout::routes) return;

  // Only the first occurrence of an expert launches useful MMA work.
  // Each nibble is a token's output slot, or 15 if it did not select it.
  const uint index = row * nano_layout::routes + i;
  const uint expert = ids[index];
  uint slots = 0xffffffffu;
  for (uint j = 0; j < grid.z * nano_layout::routes; ++j) {
    if (ids[j] != expert) continue;
    if (j < index) {
      slots = 0xffffffffu;
      break;
    }
    const uint shift = (j / nano_layout::routes) * 4;
    slots = (slots & ~(15u << shift)) | ((j % nano_layout::routes) << shift);
  }
  ids[nano_layout::rows * nano_layout::routes + index] = slots;
}

// Keep one candidate per lane per round of the selection. Bias affects
// ranking only. Resolve ties by the lowest original expert index.
kernel void nano_route(device const float *x, device const float *bias, device uint *ids, device float *factors,
                       device const float2 *table, uint lane [[thread_index_in_simdgroup]],
                       uint3 tile [[threadgroup_position_in_grid]]) {
  const uint row = tile.z;
  x += row * nano_layout::projection;
  ids += row * nano_layout::routes;
  factors += row * nano_layout::routes;
  float scores[16], ranks[16], selected[10], total = 0;
  for (uint j = 0; j < 16; ++j) {
    scores[j] = logistic(x[j * 32 + lane], table);
    ranks[j] = scores[j] + bias[j * 32 + lane];
  }
  for (uint i = 0; i < 10; ++i) {
    // Reduce values first, then recover the lowest tied index. This
    // removes the indexed load from the loop-carried dependency.
    float best = ranks[0];
    for (uint j = 1; j < 16; ++j) best = max(best, ranks[j]);
    const float top = simd_max(best);
    uint index = 512;
    for (uint j = 0; j < 16; ++j)
      if (ranks[j] == top) index = min(index, j * 32 + lane);
    const uint id = simd_min(index);
    // A malformed score must never turn the sentinel into a bank offset.
    if (id == 512 || top == -INFINITY) {
      if (lane < 10) {
        // Keep ten distinct, in-range slots for the grouped projection.
        ids[lane] = lane;
        factors[lane] = as_type<float>(0x7fc00000u);
      }
      return;
    }
    selected[i] = simd_shuffle(scores[id / 32], ushort(id % 32));
    total += selected[i];
    if (lane == id % 32) ranks[id / 32] = -INFINITY;
    if (!lane) ids[i] = id;
  }
  if (lane < 10) factors[lane] = precise::divide(selected[lane], total) * 3.16f;
}

inline float bf(float x) { return float(bfloat(x)); }

kernel void nano_embed(device const bfloat *embedding, device const uint *position, device float *streams,
                       uint3 tid [[thread_position_in_grid]]) {
  const uint i = tid.x, row = tid.z;
  streams += row * nano_layout::streams;
  streams[i] = float(embedding[position[2 + row] * 3072 + i % 3072]);
}

kernel void nano_write_fast(device float4 *streams, device const float4 *x, device const float4 *extra,
                            constant float4 *params, uint3 tid [[thread_position_in_grid]]) {
  const uint i = tid.x, row = tid.z;
  streams += row * (nano_layout::streams / 4) + i;
  const uint j = row * (nano_layout::projection / 4) + i;
  const float4 delta = float4(bfloat4(x[j])) + (params[0].z ? float4(bfloat4(extra[j])) : float4(0));
#pragma unroll
  for (uint t = 0; t < 3; ++t) {
    const float4 p = params[t];
    streams[t * 768] = float4(bfloat4(fma(delta, float4(p.x), streams[t * 768] * p.y)));
  }
}

kernel void nano_write(device float *streams, device const float *x, device const float *extra,
                       constant float4 *params, uint3 tid [[thread_position_in_grid]]) {
  const uint i = tid.x, row = tid.z;
  streams += row * nano_layout::streams;
  x += row * nano_layout::projection;
  extra += row * nano_layout::projection;
  const float4 p = params[i / 3072];
  const float delta = bf(x[i % 3072]) + (p.z ? bf(extra[i % 3072]) : 0.f);
  streams[i] = bf(fma(delta, p.x, streams[i] * p.y));
}

kernel void nano_sum(device const float *experts, device const float *factors, device float *x,
                     uint3 tid [[thread_position_in_grid]]) {
  const uint i = tid.x, row = tid.z;
  experts += row * nano_layout::activation;
  factors += row * nano_layout::routes;
  x += row * nano_layout::scratch;
  float sum = 0;
  for (uint j = 0; j < 10; ++j) sum = fma(factors[j], bf(experts[j * 768 + i]), sum);
  x[i] = bf(sum);
}

// Preserve the left-to-right FP32 norm. Stage inputs cooperatively,
// then broadcast the scalar before the final block rounding.
inline void normalize(threadgroup float *staged, device const float *w, device bfloat *out,
                      uint n, bool quant, uint lane) {
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (!lane) {
    float sum = 0;
    // GDP gates still carry FP32 values. Their host dot contracts
    // multiply-adds. For BF16 inputs the product is exact either way.
#pragma unroll 128
    for (uint i = 0; i < n; i += 4) {
      const float4 v = reinterpret_cast<threadgroup float4 *>(staged)[i / 4];
      sum = fma(v.x, v.x, sum);
      sum = fma(v.y, v.y, sum);
      sum = fma(v.z, v.z, sum);
      sum = fma(v.w, v.w, sum);
    }
    staged[n] = precise::divide(1.f, precise::sqrt(precise::divide(sum, float(n)) + 1e-5f));
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint i = lane; i < n; i += 256) {
    const float y = bf(staged[i] * staged[n] * w[i]);
    out[i] = quant ? mx(y) : bfloat(y);
  }
}

// Keep the ten FP32 FMAs in slot order and feed the rounded sum
// directly into the same RMS reduction used by nano_norm.
template <typename T, uint Stride>
inline void sum_norm(device const T *experts, device const float *factors, device const float *w,
                     device bfloat *out, uint row, uint lane, threadgroup float *staged) {
  factors += row * nano_layout::routes;
  experts += row * Stride;
  for (uint i = lane; i < 768; i += 256) {
    float sum = 0;
    for (uint j = 0; j < nano_layout::routes; ++j) sum = fma(factors[j], bf(float(experts[j * 768 + i])), sum);
    staged[i] = bf(sum);
  }
  normalize(staged, w, out + row * nano_layout::activation, 768, false, lane);
}

kernel void nano_sum_norm(device const bfloat *experts, device const float *factors,
                          device const float *w, device bfloat *out,
                          uint3 tile [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) {
  alignas(16) threadgroup float staged[769];
  sum_norm<bfloat, nano_layout::routes * 768>(experts, factors, w, out, tile.z, lane, staged);
}

kernel void nano_sum_norm_f32(device const float *experts, device const float *factors,
                              device const float *w, device bfloat *out,
                              uint3 tile [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) {
  alignas(16) threadgroup float staged[769];
  sum_norm<float, nano_layout::activation>(experts, factors, w, out, tile.z, lane, staged);
}

kernel void nano_norm(device const float *x, device const float *w, device bfloat *out, constant uint2 &params,
                      uint3 tile [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) {
  const uint group = tile.x, row = tile.z;
  x += row * nano_layout::scratch;
  out += row * nano_layout::activation;
  alignas(16) threadgroup float staged[769];
  const uint n = params.x, offset = group * n;
  for (uint i = lane; i < n; i += 256) staged[i] = x[offset + i];
  normalize(staged, w + offset, out + offset, n, params.y, lane);
}

// Read all three streams straight into the ordered RMS reduction.
inline void read_norm(device const float *streams, device const float *w, device bfloat *out,
                      float4 mix, uint lane, uint row, threadgroup float *staged) {
  streams += row * nano_layout::streams;
  out += row * nano_layout::activation;
  for (uint i = lane; i < 3072; i += 256)
    staged[i] = bf(streams[i] * mix.x + streams[3072 + i] * mix.y + streams[6144 + i] * mix.z);
  normalize(staged, w, out, 3072, mix.w != 0, lane);
}

kernel void nano_read_norm(device const float *streams, device const float *w, device bfloat *out,
                           constant float4 &mix, uint lane [[thread_index_in_threadgroup]],
                           uint3 tile [[threadgroup_position_in_grid]]) {
  alignas(16) threadgroup float staged[3073];
  read_norm(streams, w, out, mix, lane, tile.z, staged);
}

kernel void nano_read_pair(device const float *streams, device const float *shortcut, device const float *mixer,
                           device bfloat *gate, device bfloat *input, constant float4 *mix,
                           uint lane [[thread_index_in_threadgroup]], uint3 tile [[threadgroup_position_in_grid]]) {
  alignas(16) threadgroup float staged[3073];
  read_norm(streams, tile.x ? mixer : shortcut, tile.x ? input : gate, mix[tile.x], lane, tile.z, staged);
}

kernel void nano_conv(device float *x, device float4 *history, device const float4 *weights,
                      device const float2 *table, device const uint *position, uint i [[thread_position_in_grid]]) {
  for (uint row = 0; row < position[1]; ++row) {
    const float4 h = float4(history[i].yzw, bf(x[i])), w = weights[i];
    history[i] = h;
    const float y = h.x * w.x + h.y * w.y + h.z * w.z + h.w * w.w;
    x[i] = bf(y * logistic(y, table));
    x += nano_layout::projection;
  }
}

// Each SIMD group owns a contiguous eighth of the window. Read the
// three preceding samples before any group overwrites them in place.
kernel void nano_conv_window(device float *x, device float4 *history, device const float4 *weights,
                             device const float2 *table, device const uint *position,
                             uint tile [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
                             uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint i = tile * 32 + lane, rows = position[1];
  const uint start = rows * sg / 8, end = rows * (sg + 1) / 8;
  const uint stride = nano_layout::projection;
  x += i + start * stride;
  float4 h = sg ? float4(0.f, bf(*(x - 3 * stride)), bf(*(x - 2 * stride)), bf(*(x - stride))) : history[i];
  const float4 w = weights[i];
  threadgroup_barrier(mem_flags::mem_device);
  for (uint row = start; row < end; ++row) {
    h = float4(h.yzw, bf(*x));
    const float y = h.x * w.x + h.y * w.y + h.z * w.z + h.w * w.w;
    *x = bf(y * logistic(y, table));
    x += stride;
  }
  if (sg == 7) history[i] = h;
}

// Mixer layout in floats: Q, three K, three V, beta, dt, gate.
kernel void nano_gdp_prepare(device float *x, device float *params, device const float *decays,
                             device const float2 *table, uint3 tid [[thread_position_in_grid]]) {
  const uint i = tid.x, row = tid.z;
  x += row * nano_layout::projection;
  params += row * nano_layout::parameters;
  device float *v = x + i * 128;
  float sum = 0;
  for (uint j = 0; j < 128; ++j) sum += v[j] * v[j];
  const float inv = precise::divide(1.f, precise::sqrt((sum + 1e-6f) * (i < 24 ? 128.f : 1.f)));
  if (i < 24) {
    params[i] = inv;
    params[96 + i] = decays[i * 65536 + as_type<ushort>(bfloat(x[16968 + i]))];
  } else {
    for (uint j = 0; j < 128; ++j) v[j] *= inv;
    params[i] = logistic(bf(x[16896 + i - 24]), table);
  }
}

kernel void nano_gdp(device const float *x, device const float *params, device float *state, device float *y,
                     device const float2 *table, device const uint *position, uint i [[thread_position_in_grid]]) {
  for (uint row = 0; row < position[1]; ++row) {
    const uint h = i / 64;
    device float *m = state + h * 8192 + i % 64;
    float values[128];
    for (uint j = 0; j < 128; ++j) values[j] = m[j * 64] * params[96 + h];
    for (uint t = h * 3; t < h * 3 + 3; ++t) {
      device const float *key = x + 3072 + t * 128;
      float sum = 0;
      for (uint j = 0; j < 128; ++j) sum += values[j] * key[j];
      const float delta = params[24 + t] * (x[12288 + t * 64 + i % 64] - sum);
      for (uint j = 0; j < 128; ++j) values[j] = fma(delta, key[j], values[j]);
    }
    float response = 0;
    for (uint j = 0; j < 128; ++j) {
      m[j * 64] = values[j];
      response += values[j] * x[h * 128 + j];
    }
    const float gate = bf(x[16992 + i]);
    y[i] = bf(response * params[h]) * (gate * logistic(gate, table));
    x += nano_layout::projection;
    params += nano_layout::parameters;
    y += nano_layout::scratch;
  }
}

namespace nano_wy {
// Reuse the idle expert input as [head][row]. Convolution has
// already rounded K and Q to BF16. Keep their scales separate.
struct Token {
  bfloat4 vectors[4][32]; // K0, K1, K2, Q
  float4 values[64];      // V0, V1, V2, SiLU(gate)
  float4 scale;
  float4 betaDecay;
  float4 pairs;           // K0.K1, K0.K2, K1.K2
  float4 query;           // K0.Q, K1.Q, K2.Q
};
static_assert(24 * sizeof(Token) <= nano_layout::activation * sizeof(bfloat), "GDP workspace");

inline float sum4(float4 a) { return (a.x + a.y) + (a.z + a.w); }
}

// Prepare one head per SIMD group, independent across prompt positions.
kernel void nano_gdp_wy_prepare(device const float *x, device nano_wy::Token *tokens,
                                device const float *decays, device const float2 *table,
                                uint3 tile [[threadgroup_position_in_grid]], uint3 grid [[threadgroups_per_grid]],
                                uint lane [[thread_index_in_simdgroup]]) {
  const uint h = tile.x;
  x += tile.z * nano_layout::projection;
  device auto &t = tokens[h * grid.z + tile.z];
  const auto qk = reinterpret_cast<device const float4 *>(x) + lane;
  const auto keys = qk + 768 + h * 96;
  const float4 a = keys[0], b = keys[32], c = keys[64], q = qk[h * 32];
  t.vectors[0][lane] = bfloat4(a);
  t.vectors[1][lane] = bfloat4(b);
  t.vectors[2][lane] = bfloat4(c);
  t.vectors[3][lane] = bfloat4(q);

  const float4 norm = simd_sum(float4(dot(a, a), dot(b, b), dot(c, c), dot(q, q)));
  const float3 kk = simd_sum(float3(dot(a, b), dot(a, c), dot(b, c)));
  const float3 kq = simd_sum(float3(dot(a, q), dot(b, q), dot(c, q)));
  if (!lane) {
    const float4 s = precise::divide(float4(1.f), precise::sqrt((norm + 1e-6f) * float4(1, 1, 1, 128)));
    const ushort dt = as_type<ushort>(bfloat(x[16968 + h]));
    const float3 beta = float3(bfloat3(float3(x[16896 + 3 * h], x[16897 + 3 * h], x[16898 + 3 * h])));
    t.scale = s;
    t.pairs = float4(kk * s.xxy * s.yzz, 0.f);
    t.query = float4(kq * s.xyz * s.w, 0.f);
    t.betaDecay = float4(logistic(beta.x, table), logistic(beta.y, table),
                         logistic(beta.z, table), decays[h * 65536 + dt]);
  }
  for (uint i = lane; i < 64; i += 32) {
    const auto v = x + 12288 + h * 192 + i;
    const float gate = float(bfloat(x[16992 + h * 64 + i]));
    t.values[i] = float4(v[0], v[64], v[128], gate * logistic(gate, table));
  }
}

// Keep the persistent [head][key][value] state compatible with decode.
// Each eight-lane team projects one state column onto all four vectors
// before applying any update. The three deltas solve a triangular system.
kernel void nano_gdp_wy(device const nano_wy::Token *tokens [[buffer(1)]], device float *state [[buffer(2)]],
                        device float *y [[buffer(3)]], device const uint *position [[buffer(5)]],
                        uint tile [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  const uint i = tile * 4 + lane / 8, h = i / 64, segment = lane % 8;
  const uint rows = position[1];
  tokens += h * rows;
  device float *m = state + h * 8192 + i % 64 + segment * 4 * 64;
  float4 st[4];
#pragma unroll
  for (uint j = 0; j < 16; ++j) st[j / 4][j % 4] = m[(j / 4 * 32 + j % 4) * 64];

  for (uint row = 0; row < rows; ++row) {
    device const auto &t = tokens[row];
    const float4 v = t.values[i % 64], beta = t.betaDecay, scale = t.scale;
    const float3 kk = t.pairs.xyz, kq = t.query.xyz;
    float4 a[4], b[4], c[4];
    float4 da = 0, db = 0, dc = 0, dq = 0;
#pragma unroll
    for (uint j = 0; j < 4; ++j) {
      const uint k = j * 8 + segment;
      a[j] = float4(t.vectors[0][k]);
      b[j] = float4(t.vectors[1][k]);
      c[j] = float4(t.vectors[2][k]);
      da = fma(st[j], a[j], da);
      db = fma(st[j], b[j], db);
      dc = fma(st[j], c[j], dc);
      dq = fma(st[j], float4(t.vectors[3][k]), dq);
    }
    float4 p(nano_wy::sum4(da), nano_wy::sum4(db), nano_wy::sum4(dc), nano_wy::sum4(dq));
#pragma unroll
    for (ushort d = 4; d; d >>= 1) p += simd_shuffle_xor(p, d);
    p = (p * beta.w) * scale;
    const float u0 = beta.x * (v.x - p.x);
    const float u1 = beta.y * fma(-kk.x, u0, v.y - p.y);
    const float u2 = beta.z * fma(-kk.z, u1, fma(-kk.y, u0, v.z - p.z));
    const float3 update = float3(u0, u1, u2) * scale.xyz;
#pragma unroll
    for (uint j = 0; j < 4; ++j) {
      st[j] = fma(a[j], float4(update.x), st[j] * beta.w);
      st[j] = fma(b[j], float4(update.y), st[j]);
      st[j] = fma(c[j], float4(update.z), st[j]);
    }
    if (!segment) {
      const float response = fma(kq.z, u2, fma(kq.y, u1, fma(kq.x, u0, p.w)));
      y[row * nano_layout::scratch + i] = float(bfloat(response)) * v.w;
    }
  }
#pragma unroll
  for (uint j = 0; j < 16; ++j) m[(j / 4 * 32 + j % 4) * 64] = st[j / 4][j % 4];
}

kernel void nano_kv(device const float *x, device bfloat *cache, device const uint *position,
                    uint3 tid [[thread_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) {
  const uint i = tid.x, row = tid.z;
  x += row * nano_layout::projection;
  threadgroup float peaks[4];
  const float v = bf(x[4096 + i]);
  const float peak = simd_max(abs(v));
  if (!(lane % 32)) peaks[lane / 32] = peak;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  int e, a;
  const float m = frexp(max(max(peaks[0], peaks[1]), max(peaks[2], peaks[3])), e);
  frexp(v, a);
  const int step = max(a - 4, e - 18 + int(m > .875f));
  cache[(position[0] + row) * 512 + i] = bfloat(ldexp(rint(ldexp(v, -step)), step));
}

kernel void nano_scores(device const float *x, device const bfloat *cache, device const uint *position,
                        device float *scores, device const uint *selected, uint3 tid [[thread_position_in_grid]]) {
  const uint i = tid.x, row = tid.z;
  x += row * nano_layout::projection;
  scores += row * nano_layout::scores;
  const uint t = i / 16, h = i % 16;
  if (t > position[0] + row) return;
  const uint key = position[0] + row < 2048 ? t : selected[row * 2048 + t];
  float score = 0;
  for (uint j = 0; j < 256; ++j) score += bf(x[h * 256 + j]) * float(cache[key * 512 + j]);
  scores[h * 2048 + t] = score / 16.f;
}

// Compute all 64-key tile maxima first. A SIMD prefix maximum gives
// exactly the running maxima of the ordered softmax. This lets all
// probabilities and rescales run independently before the two sums.
kernel void nano_attention(device const float *scores, device const bfloat *cache, device const uint *position,
                           device bfloat *out, device const float2 *table, device const uint *selected,
                           uint3 tid [[thread_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) {
  const uint i = tid.x, row = tid.z, sg = lane / 32, l = lane % 32;
  scores += row * nano_layout::scores + (i / 256) * 2048;
  out += row * nano_layout::activation;
  threadgroup float weights[2048], peaks[32], scales[32];
  const uint visible = position[0] + row + 1, count = min(visible, 2048u);
  const uint tiles = (count + 63) / 64;
  for (uint t = sg; t < tiles; t += 8) {
    const uint j = t * 64 + l;
    const float a = j < count ? scores[j] : -INFINITY;
    const float b = j + 32 < count ? scores[j + 32] : -INFINITY;
    const float peak = simd_max(max(a, b));
    if (!l) peaks[t] = peak;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float peak = l < tiles ? peaks[l] : -INFINITY;
  for (ushort d = 1; d < 32; d *= 2) {
    const float prev = simd_shuffle_up(peak, d);
    if (l >= d) peak = max(prev, peak);
  }
  const float prev = simd_shuffle_up(peak, 1);
  if (!sg && l < tiles) scales[l] = l ? exponential(prev - peak, table) : 0.f;
  for (uint t = sg; t < tiles; t += 8) {
    const float m = simd_shuffle(peak, ushort(t));
    const uint j = t * 64 + l;
    if (j < count) weights[j] = exponential(scores[j] - m, table);
    if (j + 32 < count) weights[j + 32] = exponential(scores[j + 32] - m, table);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  cache += 256 + lane;
  float y = 0, total = 0;
  if (visible > 2048) {
    // All sparse tiles are full. Load the chronological key indices
    // in runs before issuing the dependent gathers.
    auto keys = reinterpret_cast<device const uint4 *>(selected + row * 2048);
    for (uint t = 0; t < 32; ++t) {
      y *= scales[t];
      total *= scales[t];
#pragma unroll 8
      for (uint j = 0; j < 16; ++j) {
        const uint4 key = keys[t * 16 + j];
#pragma unroll
        for (uint k = 0; k < 4; ++k) {
          const float w = weights[t * 64 + j * 4 + k];
          total += w;
          y += bf(w) * float(cache[key[k] * 512]);
        }
      }
    }
  } else {
    for (uint t = 0; t < tiles; ++t) {
      const uint start = t * 64, n = min(64u, count - start);
      y *= scales[t];
      total *= scales[t];
#pragma unroll 32
      for (uint j = 0; j < n; ++j) {
        const float w = weights[start + j];
        total += w;
        y += bf(w) * float(cache[(start + j) * 512]);
      }
    }
  }
  out[i] = mx(bf(precise::divide(y, total)));
}

kernel void nano_snapshot(device const float *streams, device float *trace, uint3 tid [[thread_position_in_grid]]) {
  const uint i = tid.x, row = tid.z;
  streams += row * nano_layout::streams;
  trace += row * nano_layout::trace;
  trace[i] = streams[i];
}

// Reduce 256 shards and then their winners. A non-finite logit wins
// with an invalid index, preserving the host error even for -inf or NaN.
kernel void nano_argmax(device const float *logits, device uint2 *partial, device uint *result,
                        constant uint &finalPass, uint3 tile [[threadgroup_position_in_grid]],
                        uint lane [[thread_index_in_simdgroup]]) {
  const uint group = tile.x, row = tile.z;
  logits += row * nano_layout::projection;
  partial += row * 256;
  result += row;
  float best = -INFINITY;
  uint id = 0xffffffffu;
  for (uint j = lane; j < (finalPass ? 256u : 1024u); j += 32) {
    const uint index = group * 1024 + j;
    const uint2 pair = finalPass ? partial[j] : uint2(as_type<uint>(logits[index]), index);
    const bool invalid = (pair.x & 0x7f800000u) == 0x7f800000u;
    const float val = invalid ? INFINITY : as_type<float>(pair.x);
    if (val > best) {
      best = val;
      id = invalid ? 0xffffffffu : pair.y;
    }
  }
  const float top = simd_max(best);
  const uint winner = simd_min(best == top ? id : 0xffffffffu);
  if (!lane) {
    if (finalPass) result[0] = winner;
    else partial[group] = uint2(as_type<uint>(top), winner);
  }
}

// Advance the next single-row decode without reading the token back on the
// CPU. The completed step still reports an invalid winner to the caller.
kernel void nano_advance(device const uint *winner, device uint *position) {
  position[0]++;
  position[2] = min(winner[0], 262143u);
}
