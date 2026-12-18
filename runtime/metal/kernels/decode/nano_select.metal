#include <metal_stdlib>
using namespace metal;

namespace nano_radix {
constexpr constant uint kTop = 2048;
constexpr constant uint kThreads = 512;
constexpr constant uint kGroups = kThreads / 32;
constexpr constant uint kCache = 256;

struct Scratch {
  // Once the first digit is resolved, only 1024 histogram bins are live.
  // Reuse the rest for positions without growing threadgroup storage.
  union {
    atomic_uint bins[4096];
    struct {
      atomic_uint bins[1024];
      uint candidates[kGroups][kCache];
      ushort offsets[kGroups][kCache];
    } refined;
  };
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
  auto bins = Bins == 4096 ? x.bins : x.refined.bins;
  constexpr uint run = Bins / kThreads;
  const uint top = Bins - 1 - tid * run;
  uint counts[run], total = 0;
#pragma unroll
  for (uint j = 0; j < run; ++j) {
    counts[j] = atomic_load_explicit(bins + top - j, memory_order_relaxed);
    total += counts[j];
    if (!Last && top - j < 1024) atomic_store_explicit(bins + top - j, 0u, memory_order_relaxed);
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
template <bool save>
inline void select_row(device const float *scores, device const uint *position, device uint *selected,
                       uint stride, uint row, uint tid, uint sg, uint lane, threadgroup nano_radix::Scratch &x) {
  using namespace nano_radix;
  if (row >= position[1]) return;
  const uint n = position[0] + row + 1;
  selected += ulong(row) * kTop;
  if (n <= kTop) {
    for (uint i = tid; i < n; i += kThreads) selected[i] = i;
    return;
  }
  scores += ulong(row) * stride;
  for (uint i = tid; i < 4096; i += kThreads) atomic_store_explicit(x.bins + i, 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll 8
  for (uint i = tid; i < n; i += kThreads) increment(x.bins, key(scores[i]) >> 20);
  uint3 cut = threshold<4096>(x, kTop, tid, sg, lane);
  uint prefix = cut.x << 20;
  // A contiguous interval per SIMD group preserves chronological order.
  // Up to 1M keys, each interval fits in 16 bits of relative addressing.
  const uint span = ((n + kThreads - 1) / kThreads) * 32;
  const uint first = min(sg * span, n), end = min(first + span, n);
  const uint begin = save ? first : sg * 32, limit = save ? end : n, step = save ? 32 : kThreads;
  auto candidates = x.refined.candidates[sg];
  auto offsets = x.refined.offsets[sg];
  uint cached = kCache + 1;
  if (cut.y != cut.z) {
    // Long prefill also retains keys strictly above the boundary bin.
    // If a group overflows, only that group has to revisit its interval.
    cached = 0;
#pragma unroll 8
    for (uint base = begin; base < limit; base += step) {
      const uint i = base + lane;
      const uint v = i < limit ? key(scores[i]) : 0u;
      const bool match = i < limit && (v >> 20) == cut.x;
      const bool keep = match || (save && (v >> 20) > cut.x);
      const uint mask = ballot(keep);
      if (match) increment(x.refined.bins, (v >> 10) & 1023u);
      if (keep) {
        const uint slot = cached + popcount(mask & ((1u << lane) - 1u));
        if (slot < kCache) {
          candidates[slot] = v;
          if (save) offsets[slot] = ushort(i - first);
        }
      }
      cached += popcount(mask);
    }
    cut = threshold<1024>(x, cut.y, tid, sg, lane);
    prefix |= cut.x << 10;
    if (cut.y != cut.z) {
      const bool fits = cached <= kCache;
      for (uint i = fits ? lane : begin + lane; i < (fits ? cached : limit); i += fits ? 32 : step) {
        const uint v = fits ? candidates[i] : key(scores[i]);
        if ((v >> 10) == (prefix >> 10)) increment(x.refined.bins, v & 1023u);
      }
      cut = threshold<1024, true>(x, cut.y, tid, sg, lane);
      prefix |= cut.x;
    }
  }

  // When the whole bin fits, prefix is its lower bound.
  const bool all = cut.y == cut.z, compact = save && cached <= kCache;
  const uint length = compact ? cached : end - first;
  uint eligible = 0, equal = 0;
#pragma unroll 8
  for (uint i = lane; i < length; i += 32) {
    const uint v = compact ? candidates[i] : key(scores[first + i]);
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
#pragma unroll 8
  for (uint base = 0; base < length; base += 32) {
    const uint i = base + lane;
    const uint v = i < length ? (compact ? candidates[i] : key(scores[first + i])) : 0u;
    bool take = i < length && v >= prefix;
    if (!all) {
      const uint same = ballot(i < length && v == prefix);
      if (v == prefix && ties + popcount(same & lower) >= cut.y) take = false;
      ties += popcount(same);
    }
    const uint keep = ballot(take);
    if (take) selected[offset + popcount(keep & lower)] = first + (compact ? uint(offsets[i]) : i);
    offset += popcount(keep);
  }
}

kernel void nano_select(device const float *scores, device const uint *position, device uint *selected,
                        constant uint &stride, uint3 tile [[threadgroup_position_in_grid]],
                        uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]]) {
  threadgroup nano_radix::Scratch x;
  const uint n = position[0] + tile.z + 1;
  if (position[1] > 1 && n >= 98304 && n <= 1048576)
    select_row<true>(scores, position, selected, stride, tile.z, tid, sg, lane, x);
  else
    select_row<false>(scores, position, selected, stride, tile.z, tid, sg, lane, x);
}

// Long decode has only one query. Split its visible prefix into 2048-key
// chunks. Separate dispatches provide device-wide barriers between digits.
// State holds the chosen prefix, the one-based rank within it, then one
// 256-bin histogram per chunk. Counts reuse that space after the last digit.
kernel void nano_digit(device const float *scores, device const uint *position, device uint *state,
                       constant uint &shift, uint group [[threadgroup_position_in_grid]],
                       uint tid [[thread_index_in_threadgroup]]) {
  using namespace nano_radix;
  const uint n = position[0] + 1, start = group * kTop;
  if (start >= n || n <= kTop) return;
  threadgroup atomic_uint bins[256];
  atomic_store_explicit(bins + tid, 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint prefix = shift == 24 ? 0u : state[0];
  const uint mask = ~(0xffffffffu >> (24 - shift));
  for (uint i = start + tid; i < min(start + kTop, n); i += 256) {
    const uint v = key(scores[i]);
    if ((v & mask) == prefix) increment(bins, (v >> shift) & 255);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  state[2 + group * 256 + tid] = atomic_load_explicit(bins + tid, memory_order_relaxed);
}

kernel void nano_cut(device const uint *position, device uint *state, constant uint &shift,
                     uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  using namespace nano_radix;
  if (position[0] < kTop) return;
  const uint digit = 255 - tid;
  uint count = 0;
  for (uint i = 0; i <= position[0] / kTop; ++i) count += state[2 + i * 256 + digit];
  const uint wanted = shift == 24 ? kTop : state[1];
  threadgroup uint sums[8];
  const uint local = simd_prefix_exclusive_sum(count);
  if (lane == 31) sums[tid / 32] = local + count;
  threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
  const uint above = local + simd_sum(lane < tid / 32 ? sums[lane] : 0u);
  if (above < wanted && wanted <= above + count) {
    state[0] = (shift == 24 ? 0u : state[0]) | (digit << shift);
    state[1] = wanted - above;
  }
}

kernel void nano_count(device const float *scores, device const uint *position, device uint *state,
                       uint group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]]) {
  using namespace nano_radix;
  const uint n = position[0] + 1, start = group * kTop;
  if (start >= n || n <= kTop) return;
  uint above = 0, same = 0;
  for (uint i = start + tid; i < min(start + kTop, n); i += 256) {
    const uint v = key(scores[i]);
    above += v > state[0];
    same += v == state[0];
  }
  threadgroup uint2 sums[8];
  const uint2 total(simd_sum(above), simd_sum(same));
  if (!lane) sums[tid / 32] = total;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint2 part = lane < 8 ? sums[lane] : uint2(0);
  const uint a = simd_sum(part.x), b = simd_sum(part.y);
  if (!tid) state[2 + group] = a | (b << 16);
}

kernel void nano_scatter(device const float *scores, device const uint *position, device const uint *state,
                         device uint *selected, uint group [[threadgroup_position_in_grid]],
                         uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  using namespace nano_radix;
  const uint n = position[0] + 1, start = group * kTop;
  if (start >= n) return;
  if (n <= kTop) {
    for (uint i = tid; i < n; i += 256) selected[i] = i;
    return;
  }
  const uint prefix = state[0], wanted = state[1], sg = tid / 32;
  // Each SIMD group owns a contiguous interval. Count earlier chunks and
  // earlier intervals separately so ties always go to the earliest keys.
  uint above = 0, same = 0;
  for (uint i = lane; i < group; i += 32) {
    const uint packed = state[2 + i];
    above += packed & 65535;
    same += packed >> 16;
  }
  uint high[8], equal[8], a = 0, b = 0;
  for (uint j = 0; j < 8; ++j) {
    const uint i = start + sg * 256 + j * 32 + lane;
    const uint v = i < n ? key(scores[i]) : 0u;
    high[j] = ballot(v > prefix);
    equal[j] = ballot(i < n && v == prefix);
    a += popcount(high[j]);
    b += popcount(equal[j]);
  }
  threadgroup uint2 sums[8];
  if (!lane) sums[sg] = uint2(a, b);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint2 earlier = lane < sg ? sums[lane] : uint2(0);
  uint ties = simd_sum(same + earlier.y);
  uint offset = simd_sum(above + earlier.x) + min(ties, wanted);
  const uint lower = (1u << lane) - 1;
  for (uint j = 0; j < 8; ++j) {
    const uint bit = 1u << lane;
    const bool take = (high[j] & bit) || ((equal[j] & bit) && ties + popcount(equal[j] & lower) < wanted);
    const uint keep = ballot(take);
    if (take) selected[offset + popcount(keep & lower)] = start + sg * 256 + j * 32 + lane;
    offset += popcount(keep);
    ties += popcount(equal[j]);
  }
}
