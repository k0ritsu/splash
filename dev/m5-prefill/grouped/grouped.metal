// Compile the original entry point and the experiments in the same translation unit.
#include "metal/kernels/decode/nano_gemv.metal"
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;

struct Group {
  uint expert, count;
  uint routes[16];
};

// One workgroup for all tokens in the window. Assign a ticket per expert, then prefix-sum
// the number of MMA tiles. Ticket order is immaterial: stores use token * 10 + slot.
kernel void regroup(device const uint *ids, device Group *groups, device uint *indirect,
                    constant uint4 &p, uint tid [[thread_index_in_threadgroup]],
                    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup atomic_uint counts[512];
  threadgroup uint offsets[512], subtotals[16];
  atomic_store_explicit(counts + tid, 0, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
#ifdef WIDE_WINDOW
  constexpr uint entries = 20; // 1024 rows × 10 routes / 512 threads
#else
  constexpr uint entries = 3;
#endif
  uint expert[entries], ticket[entries];
  for (uint i = tid, j = 0; i < p.x * 10; i += 512, ++j) {
    // Each original eight-row tile has a second half containing the slot maps.
    expert[j] = ids[i + (i / 80) * 80];
    ticket[j] = atomic_fetch_add_explicit(counts + expert[j], 1, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint n = atomic_load_explicit(counts + tid, memory_order_relaxed);
  const uint tiles = (n + p.y - 1) / p.y;
  const uint local = simd_prefix_exclusive_sum(tiles);
  const uint sum = simd_sum(tiles);
  if (!lane) subtotals[sg] = sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (!sg) {
    const uint v = lane < 16 ? subtotals[lane] : 0;
    const uint start = simd_prefix_exclusive_sum(v), total = simd_sum(v);
    if (lane < 16) subtotals[lane] = start;
    if (!lane) {
      indirect[0] = p.z;
      indirect[1] = total;
      indirect[2] = 1;
      indirect[3] = p.w;
      indirect[4] = total;
      indirect[5] = 1;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint base = local + subtotals[sg];
  offsets[tid] = base;
  for (uint j = 0; j < tiles; ++j) {
    groups[base + j].expert = tid;
    groups[base + j].count = min(p.y, n - j * p.y);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint i = tid, j = 0; i < p.x * 10; i += 512, ++j)
    groups[offsets[expert[j]] + ticket[j] / p.y].routes[ticket[j] % p.y] = i;
}

constant constexpr uint bankBytes = 4096 * 768 / 32 * 17;
inline uint inputOffset(uint route, uint k) {
  return k == 768 ? (route / 10) * nano_layout::activation : route * 4096;
}
inline uint outputOffset(uint route, uint k) {
  return (route / 10) * nano_layout::activation + (route % 10) * (k == 768 ? 4096 : 768);
}

// Preserve Splash's K order, including both FP32 chains and split boundaries.
kernel void ordered8(device const nano_gemv::Eight *x, device const uchar *bank, device float *out,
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
    threadgroup float2 parts[256];
    float2 acc[2] = {0, 0};
    nano_expert_steps<4096, 8>(x, w, tile.x * 8 + l.fn, sg * 8, l, acc);
    parts[sg * 32 + lane] = acc[0] + acc[1];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!sg && live) {
      for (uint i = 0; i < 8; ++i) total += parts[i * 32 + lane];
      dst[tile.x * 4 + l.fn / 2] = total;
    }
  }
}

// Gather BF16 activations and unpack MXFP4 directly into cooperative tensors.
// One SIMD group per 16 columns of W1, four splits per 16 columns of W2.
template<bool Quads>
inline void tensorProject(device const bfloat *x, device const uchar *bank, device float *out,
                          device const Group *groups, uint k, uint2 tile, uint sg, uint lane,
                          threadgroup float *parts) {
  constexpr auto desc = matmul2d_descriptor(16, 16, 32, false, true, false,
                                            matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> op;
  auto a = op.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
  auto b = op.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
  auto c = op.get_destination_cooperative_tensor<decltype(a), decltype(b), float>();
  device const Group &g = groups[tile.y];
  auto w = bank + g.expert * bankBytes;
  const uint col = k == 768 ? (tile.x * 2 + sg) * 16 : tile.x * 16;
  const uint start = k == 768 ? 0 : sg * 1024, length = k == 768 ? 768 : 1024;
#pragma unroll
  for (ushort i = 0; i < c.get_capacity(); ++i) c[i] = 0.f;
#pragma unroll(2)
  for (uint s = start; s < start + length; s += 32) {
    if constexpr (Quads) {
      // M5 packs four consecutive K values per lane in both cooperative inputs.
#pragma unroll
      for (ushort i = 0; i < a.get_capacity(); i += 4) {
        auto ia = a.get_multidimensional_index(i);
        uint route = uint(ia[1]) < g.count ? g.routes[ia[1]] : 0;
        auto values = *reinterpret_cast<device const bfloat4 *>(x + inputOffset(route, k) + s + ia[0]);
        auto ib = b.get_multidimensional_index(i);
        uint row = col + ib[1], j = s + ib[0];
        auto codes = nano_gemv::Codes::load(w + row * (k / 2), w + 4096 * 768 / 2 + row * (k / 32), j / 8);
        codes.packed >>= 4 * (j % 8);
#pragma unroll
        for (ushort t = 0; t < 4; ++t) {
          a[i+t] = values[t];
          b[i+t] = bfloat(codes[t]);
        }
      }
    } else {
#pragma unroll
      for (ushort i = 0; i < a.get_capacity(); ++i) {
        auto ia = a.get_multidimensional_index(i);
        uint route = uint(ia[1]) < g.count ? g.routes[ia[1]] : 0;
        a[i] = x[inputOffset(route, k) + s + ia[0]];
        auto ib = b.get_multidimensional_index(i);
        uint row = col + ib[1], j = s + ib[0];
        auto codes = nano_gemv::Codes::load(w + row * (k / 2), w + 4096 * 768 / 2 + row * (k / 32), j / 8);
        b[i] = bfloat(codes[j % 8]);
      }
    }
    op.run(a, b, c);
  }
  if (k == 4096) {
#pragma unroll
    for (ushort i = 0; i < 8; ++i) parts[sg * 256 + i * 32 + lane] = c[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg) return;
  }
#pragma unroll
  for (ushort i = 0; i < 8; ++i) {
    auto ic = c.get_multidimensional_index(i);
    if (uint(ic[1]) < g.count) {
      float total = c[i];
      if (k == 4096)
        for (uint j = 1; j < 4; ++j) total += parts[j * 256 + i * 32 + lane];
      out[outputOffset(g.routes[ic[1]], k) + col + ic[0]] = total;
    }
  }
}

kernel void mpp16(device const bfloat *x, device const uchar *bank, device float *out,
                  device const Group *groups, constant uint &k, uint2 tile [[threadgroup_position_in_grid]],
                  uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float parts[4 * 256];
  tensorProject<true>(x, bank, out, groups, k, tile, sg, lane, parts);
}

kernel void scalar16(device const bfloat *x, device const uchar *bank, device float *out,
                  device const Group *groups, constant uint &k, uint2 tile [[threadgroup_position_in_grid]],
                  uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float parts[4 * 256];
  tensorProject<false>(x, bank, out, groups, k, tile, sg, lane, parts);
}
