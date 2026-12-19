#pragma clang fp reassociate(off)
#include "metal/kernels/common/nano_grouped.h"

namespace nano_gemv {
inline half4 mxfp8_halves(uint word) {
  // Put each code's sign in bit 14 and double only that bit. Each sum
  // fits in 16 bits, including the negative subnormal encodings.
  const uint2 bits = uint2(word << 7, word >> 1) & 0x7f807f80u;
  return as_type<half4>(bits + (bits & 0x40004000u)).xzyw;
}

inline bfloat2 mxfp8_bfloat(float2 values) {
  // The checked scale exponents [10, 246] take every nonzero E4M3
  // into normal BF16 exactly, so the low 16 bits are already zero.
  return as_type<bfloat2>(as_type<ushort4>(values).yw);
}

template <bool Decode>
inline void mxfp8_step(Eight a, Eight b, uint2 u, uint2 v, float2 scale, thread float2 (&acc)[2]) {
#pragma unroll
  for (uint t = 0; t < 2; ++t) {
    const half4 left = Decode ? mxfp8_halves(u[t]) : quant_e4m3_word(u[t]);
    const half4 right = Decode ? mxfp8_halves(v[t]) : quant_e4m3_word(v[t]);
#pragma unroll
    for (uint j = 0; j < 4; ++j) {
      const float2 values = float2(left[j], right[j]) * scale;
      sgmatrix::mma_acc<bfloat>(acc[j % 2], bfloat2(a[t * 4 + j], b[t * 4 + j]),
                                Decode ? mxfp8_bfloat(values) : bfloat2(values));
    }
  }
}

template <bool BF16, bool FP8, bool PairScales = false>
inline float2 partial(device const Eight *x, device const uchar *w, uint k, uint tile, uint tiles,
                      uint sg, sgmatrix::Lane l) {
  const uint steps = k / 64, first = sg * steps / 8, last = (sg + 1) * steps / 8;
  const ulong stride = FP8 ? ulong(k) : BF16 ? ulong(k) * 2 : ulong(k / 2);
  device const uchar *w0 = w + (tile * 8 + l.fn) * stride, *w1 = w0 + stride;
  float2 acc[2] = {float2(0), float2(0)};
  if constexpr (PairScales) {
    // All Nano MXFP8 widths (3072, 4096, 12288) give an even number of
    // steps per split. Four consecutive scales cover two 64-input steps.
    auto scales = reinterpret_cast<device const uint *>(w + tiles * 8 * stride) + (tile * 8 + l.fn) * (k / 128);
    for (uint s = first; s < last; s += 2) {
      const uint2 pair = uint2(scales[s / 2], scales[k / 128 + s / 2]) >> (8 * (l.fm / 4));
#pragma unroll
      for (uint i = 0; i < 2; ++i) {
        const uint base = (s + i) * 8, run = base + l.fm;
        const uint2 u = reinterpret_cast<device const uint2 *>(w0)[run];
        const uint2 v = reinterpret_cast<device const uint2 *>(w1)[run];
        // Loader validates exponents in [10, 246], so e + 8 is finite.
        const float2 scale = as_type<float2>((((pair >> (16 * i)) & 255u) + 8u) << 23);
        mxfp8_step<true>(x[base + l.fn], x[base + l.fn + 1], u, v, scale, acc);
      }
    }
    return acc[0] + acc[1];
  }
  for (uint s = first; s < last; ++s) {
    const Eight a = x[s * 8 + l.fn], b = x[s * 8 + l.fn + 1];
    const uint run = s * 8 + l.fm;
    if constexpr (FP8) {
      device const uchar *scales = w + tiles * 8 * stride + (tile * 8 + l.fn) * (k / 32);
      const uint2 u = reinterpret_cast<device const uint2 *>(w0)[run];
      const uint2 v = reinterpret_cast<device const uint2 *>(w1)[run];
      const float2 scale = float2(quant_mxfp8_scale(scales[run / 4]), quant_mxfp8_scale(scales[k / 32 + run / 4]));
      mxfp8_step<false>(a, b, u, v, scale, acc);
    } else if constexpr (BF16) {
      const Eight u = reinterpret_cast<device const Eight *>(w0)[run];
      const Eight v = reinterpret_cast<device const Eight *>(w1)[run];
#pragma unroll
      for (uint j = 0; j < 8; ++j)
        sgmatrix::mma_acc<bfloat>(acc[j % 2], bfloat2(a[j], b[j]), bfloat2(u[j], v[j]));
    } else {
      device const uchar *scales = w + tiles * 8 * stride + (tile * 8 + l.fn) * (k / 32);
      const Codes c0 = Codes::load(w0, scales, run), c1 = Codes::load(w1, scales + k / 32, run);
#pragma unroll
      for (uint j = 0; j < 8; ++j)
        sgmatrix::mma_acc<float>(acc[j % 2], float2(a[j], b[j]), float2(c0[j], c1[j]));
    }
  }
  return acc[0] + acc[1];
}

// As in gguf_float::project, each of eight simdgroups takes a contiguous
// split of the 64-input steps. GEMV replicates one input row and keeps
// row zero. GEMM uses all eight rows with the same accumulation order.
template <bool BF16, bool FP8 = false, bool Batch = false>
inline void project(device const Eight *x, device const uchar *w, device float2 *out, uint k, uint tile, uint tiles,
                    uint sg, uint lane, threadgroup float2 *parts) {
  const auto l = sgmatrix::lane_map(lane);
  // In prefill the eight MMA rows consume distinct prompt activations.
  // A partial tile can read padded rows, but only live rows enter state updates.
  if constexpr (Batch) x += l.fm * (nano_layout::activation / 8);
  const float2 sum = partial<BF16, FP8, FP8 && !Batch>(x, w, k, tile, tiles, sg, l);
  // Combine even and odd FP32 chains first, then add splits in order.
  if constexpr (Batch) {
    parts[sg * 32 + lane] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!sg) {
      float2 total = 0;
      for (uint i = 0; i < 8; ++i) total += parts[i * 32 + lane];
      out[l.fm * (nano_layout::projection / 2) + tile * 4 + l.fn / 2] = total;
    }
  } else {
    if (!l.fm) parts[sg * 4 + l.fn / 2] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!sg && lane < 4) {
      float2 total = 0;
      for (uint i = 0; i < 8; ++i) total += parts[i * 4 + lane];
      out[tile * 4 + lane] = total;
    }
  }
}
} // namespace nano_gemv

#define NANO_GEMV(Name, BF16, FP8, Batch)                                                                  \
  kernel void Name(device const nano_gemv::Eight *x [[buffer(0)]], device const uchar *w [[buffer(1)]],    \
                   device float2 *out [[buffer(2)]], constant uint &k [[buffer(3)]],                       \
                   uint3 grid [[threadgroups_per_grid]], uint3 tile [[threadgroup_position_in_grid]],       \
                   uint sg [[simdgroup_index_in_threadgroup]],                                             \
                   uint lane [[thread_index_in_simdgroup]]) {                                              \
    threadgroup float2 parts[Batch ? 256 : 32];                                                            \
    x += tile.y * nano_layout::activation;                                                                 \
    out += tile.y * 4 * nano_layout::projection;                                                           \
    nano_gemv::project<BF16, FP8, Batch>(x, w, out, k, tile.x, grid.x, sg, lane, parts);                      \
  }
NANO_GEMV(nano_gemv_bf16, true, false, false)
NANO_GEMV(nano_gemv_mxfp8, false, true, false)
NANO_GEMV(nano_gemv_mxfp4, false, false, false)
NANO_GEMV(nano_gemm_bf16, true, false, true)
NANO_GEMV(nano_gemm_mxfp8, false, true, true)
#undef NANO_GEMV

// With many prompt rows there are enough independent tiles to run all
// eight splits in one SIMD group, without a threadgroup reduction.
#define NANO_WIDE(Name, FP8)                                                                               \
  kernel void Name(device const nano_gemv::Eight *x, device const uchar *w, device float2 *out,             \
                   constant uint &k, uint2 grid [[threadgroups_per_grid]], uint2 tile [[threadgroup_position_in_grid]], \
                   uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {   \
    const auto l = sgmatrix::lane_map(lane);                                                               \
    const uint row = tile.y * 8 + l.fm, col = tile.x * 8 + sg;                                             \
    x += row * (nano_layout::activation / 8);                                                              \
    float2 total = 0;                                                                                      \
    for (uint split = 0; split < 8; ++split)                                                               \
      total += nano_gemv::partial<!FP8, FP8>(x, w, k, col, grid.x * 8, split, l);                          \
    out[row * (nano_layout::projection / 2) + col * 4 + l.fn / 2] = total;                                 \
  }
NANO_WIDE(nano_wide_bf16, false)
NANO_WIDE(nano_wide_mxfp8, true)
#undef NANO_WIDE

// Decode two E2M1 nibbles 16 bits apart as exact binary16 values.
// The exponent bias changes by 14 and kFP4Values includes a factor
// of two. Keep the final multiply by the E8M0 scale in FP32.
inline float2 nano_unpack_pair(nano_gemv::Codes c, uint j) {
  // For nibble n, 56 - 7n has low bits n % 8 and is negative only
  // for n > 8, clearing the sign of -0. Shift by 9 for the half bits.
  // The extra 1 in the upper half absorbs a borrow from the lower one.
  const uint p = (c.packed >> (4 * j)) & 0x000f000fu;
  const uint bits = (0x70017000u - p * 0x0e00u) & 0x8e008e00u;
  return float2(as_type<half2>(bits) * 32768.h) * c.scale;
}

// Each step covers 64 inputs. Retain the two independent MMA chains
// across all steps in a split, unrolling W2 four steps at a time.
template <uint k, uint Steps, bool Batch>
inline void bank_steps(device const nano_gemv::Eight *x, device const uchar *w, uint row,
                       uint first, sgmatrix::Lane l, thread float2 (&acc)[2]) {
  if constexpr (Batch) {
    nano_expert_steps<k, Steps>(x, w, row, first, l, acc);
    return;
  }
  device const uchar *w0 = w + row * (k / 2);
  device const uchar *sc = w + 4096 * 768 / 2 + row * (k / 32);
#pragma unroll(4)
  for (uint s = 0; s < Steps; ++s) {
    const uint base = (first + s) * 8;
    const auto a = x[base + l.fn], b = x[base + l.fn + 1];
    const auto c0 = nano_gemv::Codes::load(w0, sc, base + l.fm);
    const auto c1 = nano_gemv::Codes::load(w0 + k / 2, sc + k / 32, base + l.fm);
    float2 u[4], v[4];
#pragma unroll
    for (uint i = 0; i < 4; ++i) {
      u[i] = nano_unpack_pair(c0, i);
      v[i] = nano_unpack_pair(c1, i);
    }
#pragma unroll
    for (uint j = 0; j < 8; ++j) {
      const float2 weight = float2(u[j % 4][j / 4], v[j % 4][j / 4]);
      sgmatrix::mma_acc<float>(acc[j % 2], float2(a[j], b[j]), weight);
    }
  }
}

// A bank contains 512 consecutive [codes, scales] pairs. Selection stays
// on device. The second projection consumes one activation per selected row.
template <bool Batch>
inline void project_bank(device const nano_gemv::Eight *x, device const uchar *bank, device float2 *out,
                         device const uint *ids, uint k, uint3 tile, uint sg, uint lane, threadgroup float2 *parts) {
  const auto l = sgmatrix::lane_map(lane);
  const uint index = tile.z * nano_layout::routes + tile.y;
  uint slot = tile.y;
  if constexpr (Batch) {
    const uint slots = ids[nano_layout::rows * nano_layout::routes + index];
    if (slots == 0xffffffffu) return;
    slot = (slots >> (4 * l.fm)) & 15;
    x += l.fm * (nano_layout::activation / 8);
    out += l.fm * (nano_layout::activation / 2);
  }
  device const uchar *w = bank + ids[index] * (4096 * 768 / 32 * 17);
  if (k == 768) {
    // W1 has four independent eight-row tiles per threadgroup. Each
    // simdgroup sums all eight splits locally in their original 1,2 order.
    const uint row = (tile.x * 4 + sg) * 8 + l.fn;
    float2 total = 0;
    for (uint first = 0; first < 12; first += 3) {
      float2 one[2] = {float2(0), float2(0)}, two[2] = {float2(0), float2(0)};
      bank_steps<768, 1, Batch>(x, w, row, first, l, one);
      bank_steps<768, 2, Batch>(x, w, row, first + 1, l, two);
      total += one[0] + one[1];
      total += two[0] + two[1];
    }
    if (Batch ? slot < 10 : !l.fm) out[slot * 2048 + row / 2] = total;
    return;
  }

  // W2 retains eight simdgroups per tile, one for each split.
  float2 acc[2] = {float2(0), float2(0)};
  // Inactive MMA rows use a valid activation address and never store.
  bank_steps<4096, 8, Batch>(x + min(slot, 9u) * 512, w, tile.x * 8 + l.fn, sg * 8, l, acc);
  constexpr uint stride = Batch ? 32 : 4;
  const uint pair = Batch ? lane : l.fn / 2;
  if (Batch || !l.fm) parts[sg * stride + pair] = acc[0] + acc[1];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (!sg && (Batch ? slot < 10 : !l.fm)) {
    float2 total = 0;
    for (uint i = 0; i < 8; ++i) total += parts[i * stride + pair];
    out[slot * 384 + tile.x * 4 + l.fn / 2] = total;
  }
}

kernel void nano_bank(device const nano_gemv::Eight *x, device const uchar *bank, device float2 *out,
                      device const uint *ids, constant uint &k, uint3 tile [[threadgroup_position_in_grid]],
                      uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float2 parts[32];
  project_bank<false>(x, bank, out, ids, k, tile, sg, lane, parts);
}

kernel void nano_bank_gemm(device const nano_gemv::Eight *x, device const uchar *bank, device float2 *out,
                      device const uint *ids, constant uint &k, uint3 tile [[threadgroup_position_in_grid]],
                      uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float2 parts[256];
  project_bank<true>(x, bank, out, ids, k, tile, sg, lane, parts);
}
