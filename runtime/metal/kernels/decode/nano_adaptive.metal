#include "metal/abi/QuantTables.h"
#include "metal/kernels/common/nano_layout.h"
#include <metal_stdlib>
using namespace metal;
#pragma clang fp reassociate(off)
#pragma clang fp contract(off)

namespace adaptive {
// Exact product on the 2^-266 grid. Each 16-bit digit receives at
// most 12288 signed contributions, so carry propagation fits int32.
inline uint mantissa(uint b) { return (b & 127) | ((b & 0x7f80) ? 128 : 0); }
inline uint exponent(uint b) { return max((b >> 7) & 255, 1u) - 1; }

constant constexpr uint digits = 34;
template<uint Extra = 0>
inline uint roundBins(threadgroup atomic_int *bins) {
  int carry = 0;
  for (uint i = 0; i < digits + Extra; ++i)
    carry = (carry + atomic_load_explicit(bins + i, memory_order_relaxed)) >> 16;
  const bool negative = carry < 0;
  carry = 0;
  uint head = 0, sticky = 0, previous = 0, tail = 0, top = 0;
  for (uint i = 0; i < digits + Extra; ++i) {
    int a = atomic_load_explicit(bins + i, memory_order_relaxed);
    carry += negative ? -a : a;
    uint d = uint(carry) & 65535;
    carry >>= 16;
    if (d) {
      head = (d << 16) | previous;
      sticky = tail;
      top = i * 16;
    }
    tail |= previous;
    previous = d;
  }
  if (!head) return 0;
  // The head starts at bit top-16. Subnormal spacing is 2^-133.
  const int topBit = int(top) - 16 * int(Extra);
  const int high = topBit + 15 - int(clz(head));
  const uint sign = negative ? 0x8000 : 0;
  if (high < 132) return sign;
  if (high > 393) return sign | 0x7f80;
  const int shift = max(133, high - 7) - topBit + 16;
  const uint q = head >> shift, halfWay = 1u << (shift - 1);
  const uint rem = head & ((halfWay << 1) - 1);
  const uint up = rem > halfWay || (rem == halfWay && (sticky || (q & 1)));
  return sign | (uint(max(0, high - 140)) * 128 + q + up);
}

template<bool Expert>
struct Row {
  device const ushort *x;
  device const uchar *w;
  device const uchar *scales;
  uint k;

  uint weight(uint i) const {
    if constexpr (!Expert) return reinterpret_cast<device const ushort *>(w)[i];
    const uint code = (w[i / 2] >> (4 * (i & 1))) & 15;
    const float scale = as_type<float>((uint(scales[i / 32]) - 1) << 23);
    return as_type<uint>(float(kFP4Values[code]) * scale) >> 16;
  }

  uint exact(threadgroup atomic_int *bins, uint lane) const {
    for (uint i = lane; i < digits; i += 32) atomic_store_explicit(bins + i, 0, memory_order_relaxed);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = lane; i < k; i += 32) {
      const uint a = x[i], b = weight(i), e = exponent(a) + exponent(b);
      const uint p = (mantissa(a) * mantissa(b)) << (e & 15);
      const int s = ((a ^ b) & 32768) ? -1 : 1;
      atomic_fetch_add_explicit(bins + e / 16, s * int(p & 65535), memory_order_relaxed);
      atomic_fetch_add_explicit(bins + e / 16 + 1, s * int(p >> 16), memory_order_relaxed);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    return lane ? 0 : roundBins(bins);
  }
};

// Both adjacent midpoints matter: immediately below a power of two
// BF16 spacing is half the spacing above it. Both differences are exact.
inline uint certify(float y, float bound) {
  const float a = abs(y);
  if (!(a >= 0x1p-90f && a < 0x1p112f)) return 0;
  const uint bits = as_type<uint>(a);
  const uint q = (bits + 32767 + ((bits >> 16) & 1)) & 0xffff0000u;
  const float left = as_type<float>(q - 32768);
  const float right = as_type<float>(q + 32768);
  if (min(a - left, right - a) <= bound) return 0;
  return (q >> 16) | ((as_type<uint>(y) >> 16) & 32768);
}

struct Sum {
  float hi, lo, errors;
  void add(float x) {
    const float y = hi + x, z = y - hi;
    const float e = (hi - (y - z)) + (x - z);
    hi = y;
    lo += e;
    errors += abs(e);
  }
};

template<bool Expert>
inline uint dot(Row<Expert> row, threadgroup atomic_int *bins, uint lane) {
  Sum s = {};
  uint unsafe = 0;
  for (uint i = lane; i < row.k; i += 32) {
    uint a = row.x[i], b = row.weight(i);
    const uint ea = a & 0x7fff, eb = b & 0x7fff;
    unsafe |= uint(max(ea, eb) >= 137 * 128);
    unsafe |= uint(max(ea, eb) >= 0x7f80) << 1;
    if (min(ea, eb) < 72 * 128) a = 0;
    s.add(as_type<float>(a << 16) * as_type<float>(b << 16));
  }
  for (uint step = 16; step; step >>= 1) {
    float3 t = simd_shuffle_xor(float3(s.hi, s.lo, s.errors), step);
    s.add(t.x);
    s.lo += t.y;
    s.errors += t.z;
  }
  const uint status = simd_max(unsafe);
  if (status >= 2) return 0x7fc0;
  // Use one lane's tree for the whole SIMD group, including the branch.
  const float y = simd_broadcast_first(s.hi + s.lo);
  const float errors = simd_broadcast_first(s.errors);
  const uint result = certify(y, abs(y) * 0x1p-23f + errors * 0x1p-13f + 0x1p-31f);
  if (!status && result) return result;
  return row.exact(bins, lane);
}

struct Pairs {
  half2 values[256];
};
constexpr Pairs makePairs() {
  Pairs p{};
  for (uint i = 0; i < 256; ++i) p.values[i] = half2(kFP4Values[i & 15], kFP4Values[i >> 4]);
  return p;
}
constant constexpr Pairs pairs = makePairs();

// Drop products containing an operand below 2^-55. With both
// magnitudes < 2^10 the entire omitted tail is < 12288 * 2^-45.
// Retained products lie on a 2^-124 grid, including all residuals.
inline float4 trim(ushort4 v, thread ushort4 &peak) {
  ushort4 u = v & 32767;
  peak = max(peak, u);
  return float4(as_type<bfloat4>(select(ushort4(0), v, u >= 72 * 128)));
}

// Eight independent sums per lane. The absolute-value tree bounds the
// rounding error of the signed tree without relying on MPP reduction order.
template<bool Expert>
inline uint screen(Row<Expert> row, threadgroup atomic_int *bins, uint lane) {
  float4 a = 0, b = 0, c = 0, d = 0;
  ushort4 peak = 0;
  uint scales = 0;
  for (uint j = lane; j < row.k / 8; j += 32) {
    const auto x = reinterpret_cast<device const ushort4 *>(row.x) + 2 * j;
    const float4 x0 = trim(x[0], peak), x1 = trim(x[1], peak);
    float4 w0, w1;
    if constexpr (Expert) {
      const uint codes = reinterpret_cast<device const uint *>(row.w)[j];
      const uint e = row.scales[j / 4];
      scales |= uint(e < 73 || e > 134);
      const float scale = as_type<float>((e - 1) << 23);
      w0 = float4(half4(pairs.values[codes & 255], pairs.values[(codes >> 8) & 255])) * scale;
      w1 = float4(half4(pairs.values[(codes >> 16) & 255], pairs.values[codes >> 24])) * scale;
    } else {
      auto w = reinterpret_cast<device const ushort4 *>(row.w) + 2 * j;
      w0 = trim(w[0], peak);
      w1 = trim(w[1], peak);
    }
    const float4 p = x0 * w0, q = x1 * w1;
    a += p;
    b += q;
    c += abs(p);
    d += abs(q);
  }
  a += b;
  c += d;
  float2 sum = float2((a.x + a.y) + (a.z + a.w), (c.x + c.y) + (c.z + c.w));
  for (uint step = 16; step; step >>= 1) sum += simd_shuffle_xor(sum, step);
  const float bound = sum.y * (float(row.k / 256 + 9) * 0x1p-24f) + 0x1p-31f;
  const uint result = certify(sum.x, bound);
  const bool unsafe = scales || any(peak >= 137 * 128);
  if (!simd_any(unsafe) && result) return result;
  return dot(row, bins, lane);
}
} // namespace adaptive

kernel void nano_adaptive_bank(device const ushort *x, device const uchar *bank, device uint *out,
                               device const uint *ids, constant uint &k, uint3 t [[threadgroup_position_in_grid]],
                               uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup atomic_int bins[4][adaptive::digits];
  const uint col = t.x * 4 + sg, n = k == 768 ? 4096 : 768;
  const uint base = t.z * nano_layout::activation;
  bank += ids[t.z * nano_layout::routes + t.y] * (4096 * 768 / 32 * 17);
  adaptive::Row<true> row{x + base + (k == 768 ? 0 : t.y * k), bank + col * (k / 2),
                          bank + 4096 * 768 / 2 + col * (k / 32), k};
  uint bf = adaptive::screen(row, bins[sg], lane);
  if (!lane) out[base + t.y * n + col] = bf << 16;
}

kernel void nano_adaptive_dense(device const ushort *x, device const uchar *w, device uint *out,
                                constant uint &k, uint3 t [[threadgroup_position_in_grid]],
                                uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup atomic_int bins[4][adaptive::digits];
  const uint col = t.x * 4 + sg;
  adaptive::Row<false> row{x + t.z * nano_layout::activation, w + col * k * 2, nullptr, k};
  uint bf = adaptive::screen(row, bins[sg], lane);
  if (!lane) out[t.z * nano_layout::projection + col] = bf << 16;
}

// Ten FP32 router factors times BF16 outputs. One extra digit covers
// the sixteen additional fraction bits of a factor (unit 2^-282).
kernel void nano_adaptive_sum(device const uint *experts, device const float *factors, device uint *out,
                              uint3 tid [[thread_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint count = adaptive::digits + 1;
  threadgroup atomic_int storage[8][count];
  auto bins = storage[sg];
  experts += tid.z * nano_layout::activation;
  factors += tid.z * nano_layout::routes;
  float y = 0, magnitude = 0;
  bool unsafe = false;
  for (uint j = 0; j < nano_layout::routes; ++j) {
    const uint a = experts[j * 768 + tid.x], b = as_type<uint>(factors[j]);
    const uint ea = a & 0x7fffffff, eb = b & 0x7fffffff;
    unsafe |= (ea && ea < (87u << 23)) || (eb && eb < (87u << 23)) || max(ea, eb) >= (167u << 23);
    const float x = as_type<float>(a), w = factors[j];
    y = fma(x, w, y);
    magnitude = fma(abs(x), abs(w), magnitude);
  }
  uint result = adaptive::certify(y, magnitude * 0x1p-20f);
  uint mask = simd_sum((unsafe || !result) ? 1u << lane : 0u);
  while (mask) {
    const uint owner = ctz(mask);
    mask &= mask - 1;
    for (uint i = lane; i < count; i += 32) atomic_store_explicit(bins + i, 0, memory_order_relaxed);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    const uint a = lane < 10 ? experts[lane * 768 + (tid.x & ~31u) + owner] >> 16 : 0;
    const uint b = lane < 10 ? as_type<uint>(factors[lane]) : 0;
    const bool invalid = simd_any((a & 0x7f80) == 0x7f80 || (b & 0x7f800000) == 0x7f800000);
    if (lane < 10 && !invalid) {
      const uint e = adaptive::exponent(a) + adaptive::exponent(b >> 16);
      const uint p = adaptive::mantissa(a) * ((b & 0x7fffff) | ((b & 0x7f800000) ? 0x800000 : 0));
      const int s = ((a ^ (b >> 16)) & 32768) ? -1 : 1;
      const uint low = (p << (e & 15)) & 65535, high = p >> (16 - (e & 15));
      atomic_fetch_add_explicit(bins + e / 16, s * int(low), memory_order_relaxed);
      atomic_fetch_add_explicit(bins + e / 16 + 1, s * int(high & 65535), memory_order_relaxed);
      atomic_fetch_add_explicit(bins + e / 16 + 2, s * int(high >> 16), memory_order_relaxed);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == owner) result = invalid ? 0x7fc0 : adaptive::roundBins<1>(bins);
    simdgroup_barrier(mem_flags::mem_threadgroup);
  }
  out[tid.z * nano_layout::scratch + tid.x] = result << 16;
}
