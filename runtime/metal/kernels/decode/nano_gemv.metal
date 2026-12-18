#pragma clang fp reassociate(off)
#include "metal/abi/QuantTables.h"
#include "metal/kernels/common/sgmatrix.h"

namespace nano_gemv {
struct Eight {
  uint4 pairs;
  bfloat operator[](uint i) const { return as_type<bfloat2>(pairs[i / 2])[i % 2]; }
};

// A native MXFP4 block is one exponent and 16 bytes of paired codes.
// Runs 0 and 1 take the low nibbles, 2 and 3 the high ones. Packed
// loads allow the 17-byte stride without reading into the next block.
struct Codes {
  uint2 packed;
  float scale;
  static Codes load(device const uchar *block, uint run) {
    const uint e = block[0];
    const uint offset = 1 + (run & 1) * 8;
    const auto p = reinterpret_cast<device const packed_uchar4 *>(block + offset);
    const uint2 q = uint2(as_type<uint>(p[0]), as_type<uint>(p[1]));
    return {(q >> ((run & 2) * 2)) & 0x0f0f0f0f, as_type<float>(e < 2 ? 0x00200000u << e : (e - 1) << 23)};
  }
  float operator[](uint i) const {
    const uchar code = as_type<uchar4>(packed[i / 4])[i % 4];
    return scale * float(kFP4Values[code]);
  }
};

// As in gguf_float::project, each of eight simdgroups takes a contiguous
// split of the 64-input steps. Replicate x across the MMA rows so every
// lane loads unconditionally. Only row zero contributes to the result.
template <bool BF16>
inline void project(device const Eight *x, device const uchar *w, device float2 *out, uint k, uint tile,
                    uint sg, uint lane, threadgroup float2 *parts) {
  const auto l = sgmatrix::lane_map(lane);
  const uint steps = k / 64, first = sg * steps / 8, last = (sg + 1) * steps / 8;
  const ulong stride = BF16 ? ulong(k) * 2 : ulong(k / 32) * 17;
  device const uchar *w0 = w + (tile * 8 + l.fn) * stride, *w1 = w0 + stride;
  float2 acc[2] = {float2(0), float2(0)};
  for (uint s = first; s < last; ++s) {
    const Eight a = x[s * 8 + l.fn], b = x[s * 8 + l.fn + 1];
    const uint run = s * 8 + l.fm;
    if constexpr (BF16) {
      const Eight u = reinterpret_cast<device const Eight *>(w0)[run];
      const Eight v = reinterpret_cast<device const Eight *>(w1)[run];
#pragma unroll
      for (uint j = 0; j < 8; ++j)
        sgmatrix::mma_acc<bfloat>(acc[j % 2], bfloat2(a[j], b[j]), bfloat2(u[j], v[j]));
    } else {
      const uint block = run / 4 * 17;
      const Codes c0 = Codes::load(w0 + block, run), c1 = Codes::load(w1 + block, run);
#pragma unroll
      for (uint j = 0; j < 8; ++j)
        sgmatrix::mma_acc<float>(acc[j % 2], float2(a[j], b[j]), float2(c0[j], c1[j]));
    }
  }
  // Combine even and odd FP32 chains first, then add splits in order.
  if (!l.fm) parts[sg * 4 + l.fn / 2] = acc[0] + acc[1];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (!sg && lane < 4) {
    float2 total = 0;
    for (uint i = 0; i < 8; ++i) total += parts[i * 4 + lane];
    out[tile * 4 + lane] = total;
  }
}
} // namespace nano_gemv

#define NANO_GEMV(Name, BF16)                                                                                 \
  kernel void Name(device const nano_gemv::Eight *x [[buffer(0)]], device const uchar *w [[buffer(1)]],        \
                   device float2 *out [[buffer(2)]], constant uint &k [[buffer(3)]],                            \
                   uint tile [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],     \
                   uint lane [[thread_index_in_simdgroup]]) {                                                 \
    threadgroup float2 parts[32];                                                                             \
    nano_gemv::project<BF16>(x, w, out, k, tile, sg, lane, parts);                                             \
  }
NANO_GEMV(nano_gemv_bf16, true)
NANO_GEMV(nano_gemv_mxfp4, false)
#undef NANO_GEMV
