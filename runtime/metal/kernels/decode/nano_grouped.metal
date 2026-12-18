#pragma clang fp reassociate(off)
#include "metal/kernels/common/nano_activation.h"
#include "metal/kernels/common/nano_grouped.h"
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using nano_grouped::Group;
using nano_grouped::experts;

// One thread per expert. Counting and scattering in separate passes keeps
// scratch fixed even when 4096 rows supply 80 assignments per thread.
// p = {rows, routes per tile (8 or 32), W1 grid width, W2 grid width}.
kernel void nano_regroup(device const uint *ids, device Group *groups, device uint *indirect,
                         constant uint4 &p, uint tid [[thread_index_in_threadgroup]],
                         uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup atomic_uint cursor[experts];
  threadgroup uint ends[experts], subtotals[experts / 32];
  const uint assignments = p.x * nano_layout::routes;
  atomic_store_explicit(cursor + tid, 0, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint i = tid; i < assignments; i += experts)
    atomic_fetch_add_explicit(cursor + ids[i], 1, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Scan padded lengths so every expert starts on a tile boundary.
  const uint shift = p.y == 8 ? 3 : 5;
  // Each 32-route MPP tile uses two consecutive 16-route records.
  // The first count also tells the kernel whether the second is live.
  const uint recordShift = p.y == 8 ? 3 : 4;
  const uint mask = (1u << recordShift) - 1;
  const uint count = atomic_load_explicit(cursor + tid, memory_order_relaxed);
  const uint padded = (count + p.y - 1) & ~(p.y - 1);
  const uint local = simd_prefix_exclusive_sum(padded), sum = simd_sum(padded);
  if (!lane) subtotals[sg] = sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (!sg) {
    const uint n = lane < experts / 32 ? subtotals[lane] : 0;
    const uint offset = simd_prefix_exclusive_sum(n), tiles = simd_sum(n) >> shift;
    if (lane < experts / 32) subtotals[lane] = offset;
    if (!lane) {
      indirect[0] = p.z;
      indirect[1] = tiles;
      indirect[2] = 1;
      indirect[3] = p.w;
      indirect[4] = tiles;
      indirect[5] = 1;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint base = subtotals[sg] + local;
  ends[tid] = base + count;
  atomic_store_explicit(cursor + tid, base, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // The first slot owns the header, even for an expert spanning many
  // tiles. Ticket order is immaterial since both projections scatter back.
  for (uint i = tid; i < assignments; i += experts) {
    const uint expert = ids[i];
    const uint index = atomic_fetch_add_explicit(cursor + expert, 1, memory_order_relaxed);
    device Group &g = groups[index >> recordShift];
    if (!(index & mask)) {
      g.expert = expert;
      g.count = min(p.y, ends[expert] - index);
    }
    g.routes[index & mask] = i;
  }
}

constant constexpr uint bankBytes = 4096 * 768 / 32 * 17;

// W1 reads one latent per token. W2 reads each slot's own activation.
// Both write in router order so nano_sum retains its ten-term FMA order.
inline uint inputOffset(uint route, uint k) {
  const uint row = route / nano_layout::routes, slot = route % nano_layout::routes;
  return row * nano_layout::activation + (k == 768 ? 0 : slot * 4096);
}
inline uint outputOffset(uint route, uint k) {
  const uint row = route / nano_layout::routes, slot = route % nano_layout::routes;
  return row * nano_layout::activation + slot * (k == 768 ? 4096 : 768);
}

// Preserve Splash's K order, including both FP32 chains and split boundaries.
kernel void nano_ordered8(device const nano_gemv::Eight *x, device const uchar *bank, device float *out,
                          device const Group *groups, constant uint &k, uint2 tile [[threadgroup_position_in_grid]],
                          uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  const auto l = sgmatrix::lane_map(lane);
  device const Group &g = groups[tile.y];
  const bool live = l.fm < g.count;
  const uint route = live ? g.routes[l.fm] : 0;
  x += inputOffset(route, k) / 8;
  auto dst = reinterpret_cast<device float2 *>(out + outputOffset(route, k));
  auto w = bank + g.expert * bankBytes;
  float2 total = 0;
  if (k == 768) {
    const uint row = (tile.x * 4 + sg) * 8 + l.fn;
    for (uint first = 0; first < 12; first += 3) {
      float2 one[2] = {0, 0}, two[2] = {0, 0};
      nano_expert_steps<768, 1>(x, w, row, first, l, one);
      nano_expert_steps<768, 2>(x, w, row, first + 1, l, two);
      total += one[0] + one[1];
      total += two[0] + two[1];
    }
    if (live) dst[row / 2] = total;
  } else {
    // A SIMD group owns all eight K splits for its eight output columns.
    // Keep the ordered sum in registers instead of exchanging partials.
    const uint row = (tile.x * 8 + sg) * 8 + l.fn;
    for (uint split = 0; split < 8; ++split) {
      float2 acc[2] = {0, 0};
      nano_expert_steps<4096, 8>(x, w, row, split * 8, l, acc);
      total += acc[0] + acc[1];
    }
    if (live) dst[row / 2] = total;
  }
}

template <class A>
inline void loadExpert(thread A &a, device const bfloat *x, device const Group &g, uint k, uint s) {
  // M5 packs four consecutive K values per lane in both cooperative inputs.
#pragma unroll
  for (ushort i = 0; i < a.get_capacity(); i += 4) {
    auto ia = a.get_multidimensional_index(i);
    const uint route = uint(ia[1]) < g.count ? g.routes[ia[1]] : 0;
    const auto values = *reinterpret_cast<device const bfloat4 *>(x + inputOffset(route, k) + s + ia[0]);
#pragma unroll
    for (ushort t = 0; t < 4; ++t) a[i + t] = values[t];
  }
}

template <class C, class Out>
inline void storeExpert(thread C &c, device Out *out, device const Group &g, uint k,
                        uint col, uint lane, threadgroup float *tileValues) {
  // W1 owns exactly one quantization block per route. Reorder the
  // cooperative fragment locally before computing its SIMD maximum.
  if (k == 768) {
#pragma unroll
    for (ushort i = 0; i < c.get_capacity(); ++i) {
      auto ic = c.get_multidimensional_index(i);
      tileValues[ic[1] * 32 + ic[0]] = c[i];
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    auto dst = reinterpret_cast<device ushort *>(out);
    for (uint r = 0; r < min(g.count, 16u); ++r)
      dst[outputOffset(g.routes[r], k) + col + lane] = nano_activate_block(tileValues[r * 32 + lane], true);
    return;
  }
#pragma unroll
  for (ushort i = 0; i < c.get_capacity(); ++i) {
    auto ic = c.get_multidimensional_index(i);
    if (uint(ic[1]) < g.count) {
      const uint route = g.routes[ic[1]];
      // The fast reduction consumes BF16 in router order. Keep the
      // full FP32 layout for standalone MPP diagnostics.
      const uint offset = sizeof(Out) == 2 ? route * 768 : outputOffset(route, k);
      out[offset + col + ic[0]] = Out(c[i]);
    }
  }
}

// Each aligned byte contains two E2M1 codes sharing a scale. Decode
// both with one constant load, keeping the original FP32 scaling.
struct ExpertPairs {
  half2 values[256];
};
constexpr ExpertPairs makeExpertPairs() {
  ExpertPairs result{};
  for (uint i = 0; i < 256; ++i) result.values[i] = half2(kFP4Values[i & 15], kFP4Values[i >> 4]);
  return result;
}
constant constexpr ExpertPairs expertPairs = makeExpertPairs();

// Share one expanded MXFP4 fragment between two independent 16-row
// products. Singletons retain the same 16x32 shape and K traversal.
template <ushort Tiles, class Out>
inline void expertTiles(device const bfloat *x, device const uchar *w, device Out *out,
                        device const Group *groups, uint k, uint col, uint lane, threadgroup float *tileValues) {
  using namespace mpp::tensor_ops;

  constexpr auto desc = matmul2d_descriptor(16, 32, 32, false, true, false,
                                            matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> op;
  auto a = op.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
  auto b = op.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
  auto c0 = op.get_destination_cooperative_tensor<decltype(a), decltype(b), float>();
  auto c1 = op.get_destination_cooperative_tensor<decltype(a), decltype(b), float>();
#pragma unroll
  for (ushort i = 0; i < c0.get_capacity(); ++i) {
    c0[i] = 0.f;
    if constexpr (Tiles == 2) c1[i] = 0.f;
  }
#pragma unroll(2)
  for (uint s = 0; s < k; s += 32) {
#pragma unroll
    for (ushort i = 0; i < b.get_capacity(); i += 4) {
      auto ib = b.get_multidimensional_index(i);
      const uint row = col + ib[1], j = s + ib[0];
      auto codes = nano_gemv::Codes::load(w + row * (k / 2), w + 4096 * 768 / 2 + row * (k / 32), j / 8);
      codes.packed >>= 4 * (j % 8);
#pragma unroll
      for (ushort t = 0; t < 4; t += 2) {
        const float2 pair = float2(expertPairs.values[(codes.packed >> (4 * t)) & 255]) * codes.scale;
        b[i + t] = bfloat(pair.x);
        b[i + t + 1] = bfloat(pair.y);
      }
    }
    loadExpert(a, x, groups[0], k, s);
    op.run(a, b, c0);
    if constexpr (Tiles == 2) {
      loadExpert(a, x, groups[1], k, s);
      op.run(a, b, c1);
    }
  }
  storeExpert(c0, out, groups[0], k, col, lane, tileValues);
  if constexpr (Tiles == 2) {
    // All reads of the first activation block must finish before reuse.
    if (k == 768) simdgroup_barrier(mem_flags::mem_threadgroup);
    storeExpert(c1, out, groups[1], k, col, lane, tileValues);
  }
}

kernel void nano_mpp16(device const bfloat *x, device const uchar *bank, device float *out,
                       device const Group *groups, constant uint &k, uint2 tile [[threadgroup_position_in_grid]],
                       uint sg [[simdgroup_index_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]]) {
  groups += 2 * tile.y;
  auto w = bank + groups->expert * bankBytes;
  const uint col = (tile.x * (k == 768 ? 1 : 2) + sg) * 32;
  threadgroup float tileValues[16 * 32];
  if (k == 768) {
    if (groups->count > 16)
      expertTiles<2>(x, w, out, groups, 768, col, lane, tileValues);
    else
      expertTiles<1>(x, w, out, groups, 768, col, lane, tileValues);
  } else if (groups->count > 16) {
    expertTiles<2>(x, w, out, groups, 4096, col, lane, tileValues);
  } else {
    expertTiles<1>(x, w, out, groups, 4096, col, lane, tileValues);
  }
}

kernel void nano_w2_fast(device const bfloat *x, device const uchar *bank, device bfloat *out,
                         device const Group *groups, uint2 tile [[threadgroup_position_in_grid]],
                         uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  groups += 2 * tile.y;
  auto w = bank + groups->expert * bankBytes;
  const uint col = (tile.x * 2 + sg) * 32;
  if (groups->count > 16)
    expertTiles<2>(x, w, out, groups, 4096, col, lane, nullptr);
  else
    expertTiles<1>(x, w, out, groups, 4096, col, lane, nullptr);
}
