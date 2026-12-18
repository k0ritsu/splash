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
inline uint roundBins(threadgroup atomic_int *bins) {
  int carry = 0;
  for (uint i = 0; i < digits; ++i)
    carry = (carry + atomic_load_explicit(bins + i, memory_order_relaxed)) >> 16;
  const bool negative = carry < 0;
  carry = 0;
  uint head = 0, sticky = 0, previous = 0, tail = 0, top = 0;
  for (uint i = 0; i < digits; ++i) {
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
  const int high = int(top) + 15 - int(clz(head));
  const uint sign = negative ? 0x8000 : 0;
  if (high < 132) return sign;
  if (high > 393) return sign | 0x7f80;
  const int shift = max(133, high - 7) - int(top) + 16;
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
    // Every nonzero operand in the filter is normal with exponent
    // in [-48,48]. Even the least bit of a product is normal.
    unsafe |= uint((ea && ea < 79 * 128) || (eb && eb < 79 * 128) || max(ea, eb) >= 176 * 128);
    unsafe |= uint(max(ea, eb) >= 0x7f80) << 1;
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
  const uint bits = as_type<uint>(y);
  const float mid = as_type<float>((bits & 0xffff0000u) | 32768);
  const float bound = abs(y) * 0x1p-23f + errors * 0x1p-13f;
  if (!status && abs(y) >= 0x1p-90f && abs(y - mid) > bound)
    return (bits + 32767 + ((bits >> 16) & 1)) >> 16;
  return row.exact(bins, lane);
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
  uint bf = adaptive::dot(row, bins[sg], lane);
  if (!lane) out[base + t.y * n + col] = bf << 16;
}

kernel void nano_adaptive_dense(device const ushort *x, device const uchar *w, device uint *out,
                                constant uint &k, uint3 t [[threadgroup_position_in_grid]],
                                uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup atomic_int bins[4][adaptive::digits];
  const uint col = t.x * 4 + sg;
  adaptive::Row<false> row{x + t.z * nano_layout::activation, w + col * k * 2, nullptr, k};
  uint bf = adaptive::dot(row, bins[sg], lane);
  if (!lane) out[t.z * nano_layout::projection + col] = bf << 16;
}
