#pragma once
#include "metal/kernels/common/nano_layout.h"

namespace nano_grouped {
enum : unsigned { experts = 512 };

struct Group {
  unsigned expert, count;
  unsigned routes[16];
};

// Each expert can add at most one partially filled tile.
constexpr unsigned capacity(unsigned rows, unsigned width) {
  return (rows * nano_layout::routes + width - 1) / width + experts;
}
} // namespace nano_grouped

#ifdef __METAL_VERSION__
#include "metal/kernels/common/quant_formats.h"
#include "metal/kernels/common/sgmatrix.h"

namespace nano_gemv {
struct Eight {
  uint4 pairs;
  bfloat operator[](uint i) const { return as_type<bfloat2>(pairs[i / 2])[i % 2]; }
};

// Each aligned word contains eight consecutive E2M1 codes. Four words
// share one exponent in the scale plane following the packed codes.
struct Codes {
  uint packed;
  float scale;
  static Codes load(device const uchar *row, device const uchar *scales, uint run) {
    const uint e = scales[run / 4];
    return {reinterpret_cast<device const uint *>(row)[run],
            as_type<float>(e < 2 ? 0x00200000u << e : (e - 1) << 23)};
  }
  float operator[](uint i) const {
    const uint code = (packed >> (4 * i)) & 15;
    return scale * float(kFP4Values[code]);
  }
};
} // namespace nano_gemv

// Each step covers 64 inputs. Retain the two independent MMA chains
// across all steps in a split, unrolling W2 four steps at a time.
template <uint k, uint Steps>
inline void nano_expert_steps(device const nano_gemv::Eight *x, device const uchar *w, uint row,
                              uint first, sgmatrix::Lane l, thread float2 (&acc)[2]) {
  device const uchar *w0 = w + row * (k / 2);
  device const uchar *sc = w + 4096 * 768 / 2 + row * (k / 32);
#pragma unroll(4)
  for (uint s = 0; s < Steps; ++s) {
    const uint base = (first + s) * 8;
    const auto a = x[base + l.fn], b = x[base + l.fn + 1];
    const auto c0 = nano_gemv::Codes::load(w0, sc, base + l.fm);
    const auto c1 = nano_gemv::Codes::load(w0 + k / 2, sc + k / 32, base + l.fm);
#pragma unroll
    for (uint j = 0; j < 8; ++j)
      sgmatrix::mma_acc<float>(acc[j % 2], float2(a[j], b[j]), float2(c0[j], c1[j]));
  }
}
#endif
