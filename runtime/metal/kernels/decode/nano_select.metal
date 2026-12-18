#include <metal_stdlib>
using namespace metal;

namespace nano_radix {
constexpr constant uint kTop = 2048;
constexpr constant uint kThreads = 512;
constexpr constant uint kGroups = kThreads / 32;
constexpr constant uint kCache = 192;

struct Scratch {
  atomic_uint bins[4096];
  uint candidates[kGroups][kCache];
  uint totals[kGroups];
  uint2 counts[kGroups];
  uint3 cutoff;
};

// Ascending unsigned order, with both zeros tied and NaNs below -infinity.
inline uint key(float score) {
  const uint bits = as_type<uint>(score), magnitude = bits & 0x7fffffffu;
  if (magnitude > 0x7f800000u) return 0;
  return (bits >> 31) && magnitude ? ~bits : magnitude | 0x80000000u;
}

inline uint ballot(bool test) {
  return uint(static_cast<simd_vote::vote_t>(simd_ballot(test)));
}

// Collapse a uniform digit to one increment, including a partial SIMD group.
inline void increment(threadgroup atomic_uint *bins, uint digit) {
  if (simd_all(digit == simd_broadcast_first(digit))) {
    const uint n = simd_sum(1u);
    if (simd_is_first()) atomic_fetch_add_explicit(bins + digit, n, memory_order_relaxed);
  } else {
    atomic_fetch_add_explicit(bins + digit, 1u, memory_order_relaxed);
  }
}

// Scan from the highest digit. Only the thread spanning rank 'wanted'
// publishes (digit, remaining rank, population). Clear the next 1024 bins
// while reading them so the scan barriers also prepare the next pass.
template <uint Bins, bool Last = false>
inline uint3 threshold(threadgroup Scratch &x, uint wanted, uint tid, uint sg, uint lane) {
  threadgroup_barrier(mem_flags::mem_threadgroup);
  constexpr uint run = Bins / kThreads;
  const uint top = Bins - 1 - tid * run;
  uint counts[run], total = 0;
#pragma unroll
  for (uint j = 0; j < run; ++j) {
    counts[j] = atomic_load_explicit(x.bins + top - j, memory_order_relaxed);
    total += counts[j];
    if (!Last && top - j < 1024) atomic_store_explicit(x.bins + top - j, 0u, memory_order_relaxed);
  }
  const uint end = simd_prefix_inclusive_sum(total);
  if (lane == 31) x.totals[sg] = end;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint above = simd_sum(lane < sg ? x.totals[lane] : 0u) + end - total;
  if (above < wanted && wanted <= above + total) {
    for (uint j = 0; j < run; ++j) {
      if (wanted <= above + counts[j]) {
        x.cutoff = uint3(top - j, wanted - above, counts[j]);
        break;
      }
      above += counts[j];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return x.cutoff;
}
} // namespace nano_radix

// One 512-thread group per row. Refine only the boundary bin (12 + 10 + 10
// bits), stopping as soon as the entire bin fits.
kernel void nano_select(device const float *scores, device const uint *position, device uint *selected,
                        constant uint &stride, uint3 tile [[threadgroup_position_in_grid]],
                        uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]]) {
  using namespace nano_radix;
  const uint row = tile.z;
  if (row >= position[1]) return;
  const uint n = position[0] + row + 1;
  selected += ulong(row) * kTop;
  if (n <= kTop) {
    for (uint i = tid; i < n; i += kThreads) selected[i] = i;
    return;
  }
  scores += ulong(row) * stride;
  threadgroup Scratch x;
  for (uint i = tid; i < 4096; i += kThreads) atomic_store_explicit(x.bins + i, 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint i = tid; i < n; i += kThreads) increment(x.bins, key(scores[i]) >> 20);
  uint3 cut = threshold<4096>(x, kTop, tid, sg, lane);
  uint prefix = cut.x << 20;
  if (cut.y != cut.z) {
    // Pack each SIMD group's matches independently. Only groups that
    // overflow their cache need to read scores again for the low bits.
    uint cached = 0;
    for (uint base = sg * 32; base < n; base += kThreads) {
      const uint i = base + lane;
      const uint v = i < n ? key(scores[i]) : 0u;
      const bool match = i < n && (v >> 20) == cut.x;
      const uint mask = ballot(match);
      if (match) {
        increment(x.bins, (v >> 10) & 1023u);
        const uint slot = cached + popcount(mask & ((1u << lane) - 1u));
        if (slot < kCache) x.candidates[sg][slot] = v;
      }
      cached += popcount(mask);
    }
    cut = threshold<1024>(x, cut.y, tid, sg, lane);
    prefix |= cut.x << 10;
    if (cut.y != cut.z) {
      const bool fits = cached <= kCache;
      for (uint i = fits ? lane : tid; i < (fits ? cached : n); i += fits ? 32 : kThreads) {
        const uint v = fits ? x.candidates[sg][i] : key(scores[i]);
        if ((v >> 10) == (prefix >> 10)) increment(x.bins, v & 1023u);
      }
      cut = threshold<1024, true>(x, cut.y, tid, sg, lane);
      prefix |= cut.x;
    }
  }

  // Consecutive runs give each SIMD group both its output offset and the
  // number of earlier ties. When the whole bin fits, prefix is its lower bound.
  const bool all = cut.y == cut.z;
  const uint span = ((n + kThreads - 1) / kThreads) * 32;
  const uint first = sg * span, end = min(first + span, n);
  uint eligible = 0, equal = 0;
  for (uint i = first + lane; i < end; i += 32) {
    const uint v = key(scores[i]);
    eligible += v >= prefix;
    equal += !all && v == prefix;
  }
  const uint2 totals = uint2(simd_sum(eligible - equal), simd_sum(equal));
  if (!lane) x.counts[sg] = totals;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint2 earlier = lane < sg ? x.counts[lane] : uint2(0);
  uint ties = simd_sum(earlier.y);
  uint offset = simd_sum(earlier.x) + min(ties, cut.y);
  const uint lower = (1u << lane) - 1u;
  for (uint base = first; base < end; base += 32) {
    const uint i = base + lane;
    const uint v = i < end ? key(scores[i]) : 0u;
    bool take = i < end && v >= prefix;
    if (!all) {
      const uint same = ballot(i < end && v == prefix);
      if (v == prefix && ties + popcount(same & lower) >= cut.y) take = false;
      ties += popcount(same);
    }
    const uint keep = ballot(take);
    if (take) selected[offset + popcount(keep & lower)] = i;
    offset += popcount(keep);
  }
}
