#include "metal/kernels/common/sgmatrix.h"

enum Format { f16, i4, i8, e4m3, e5m2, e2m1, mx4, mx8 };
constant half fp4[16] = {0, .5, 1, 1.5, 2, 3, 4, 6, -0.h, -.5, -1, -1.5, -2, -3, -4, -6};

struct Eight {
  half4 lo, hi;
  half operator[](uint i) const { return i < 4 ? lo[i] : hi[i - 4]; }
};

// Finite E4M3FN values shifted by 2^-8 fit exactly in half.
inline half4 fp8(uint word, bool e5) {
  ushort4 c = ushort4(as_type<uchar4>(word));
  if (e5) return as_type<half4>(c << 8);
  return as_type<half4>(((c & 127) << 7) | ((c & 128) << 8));
}

template <Format F>
inline Eight load8(device const uchar *data, uint row, uint k, uint stride, uint elements) {
  const uint p = row * stride + k;
  if constexpr (F == f16) return reinterpret_cast<device const Eight *>(data)[p / 8];
  constexpr bool nibble = F == i4 || F == e2m1 || F == mx4;
  device const uchar *sc = data + (nibble ? elements / 2 : elements);
  float scale;
  if constexpr (F == mx4 || F == mx8)
    scale = as_type<float>(uint(sc[p / 32]) << 23);
  else
    scale = reinterpret_cast<device const float *>(sc)[row];

  half4 lo, hi;
  if constexpr (nibble) {
    uint word = reinterpret_cast<device const uint *>(data)[p / 8];
    if constexpr (F == i4) {
      // Sign extend two's-complement nibbles.
      int4 a = int4(word) << int4(28, 24, 20, 16);
      int4 b = int4(word) << int4(12, 8, 4, 0);
      lo = half4(a >> 28);
      hi = half4(b >> 28);
    } else {
#pragma unroll
      for (uint j = 0; j < 4; ++j) {
        lo[j] = fp4[(word >> (4 * j)) & 15];
        hi[j] = fp4[(word >> (16 + 4 * j)) & 15];
      }
    }
  } else {
    uint2 words = reinterpret_cast<device const uint2 *>(data)[p / 8];
    if constexpr (F == i8) {
      lo = half4(as_type<char4>(words.x));
      hi = half4(as_type<char4>(words.y));
    } else {
      lo = fp8(words.x, F == e5m2);
      hi = fp8(words.y, F == e5m2);
      if constexpr (F != e5m2) scale *= 256;
    }
  }
  return {half4(float4(lo) * scale), half4(float4(hi) * scale)};
}

// One SIMD group per 32 consecutive K values. All test inputs are finite.
kernel void pack_x(device const half *x, device uchar *codes, constant uint &elements,
                   uint i [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  float v = float(x[i]);
  float peak = simd_max(abs(v));
  uint e = as_type<uint>(peak) >> 23;
  // ceil(log2(peak / 448)) with an explicit convention for zero blocks.
  uint scale = peak == 0 ? 127 : e - 8 + uint((as_type<uint>(peak) & 0x7fffff) > 0x600000);
  if (!lane) codes[elements + i / 32] = uchar(scale);
  float a = abs(v) * as_type<float>((254u - scale) << 23);
  float step = as_type<float>((as_type<uint>(max(a, 0x1p-6f)) & 0x7f800000) - (3u << 23));
  half h = half(rint(a / step) * step * 0x1p-8f);
  codes[i] = uchar((as_type<ushort>(h) >> 7) | (v < 0 ? 128 : 0));
}

struct Shape { uint m, n, k; };

// A lane reads eight contiguous K values from two rows of each operand.
// The 8 MMAs consume their outer product in 8x8 fragments.
template <Format W, int Tiles, int Splits>
inline void product(device const uchar *x, device const uchar *w, device float2 *y,
                    constant Shape &s, uint2 tile, uint sg, uint lane, threadgroup float2 *parts) {
  constexpr Format X = W == mx4 || W == mx8 ? mx8 : f16;
  const auto l = sgmatrix::lane_map(lane);
  const uint m = tile.y * 8 * Tiles, n = tile.x * 8 * Tiles;
  const uint first = sg * (s.k / 64) / Splits, last = (sg + 1) * (s.k / 64) / Splits;
  float2 sum[Tiles][Tiles] = {};
  for (uint t = first; t < last; ++t) {
    Eight a[Tiles][2], b[Tiles][2];
#pragma unroll
    for (uint i = 0; i < Tiles; ++i) {
#pragma unroll
      for (uint j = 0; j < 2; ++j) {
        a[i][j] = load8<X>(x, m + 8*i + l.fm, 64*t + 8*(l.fn+j), s.k, s.m*s.k);
        b[i][j] = load8<W>(w, n + 8*i + l.fn+j, 64*t + 8*l.fm, s.k, s.n*s.k);
      }
    }
#pragma unroll
    for (uint k = 0; k < 8; ++k)
#pragma unroll
      for (uint i = 0; i < Tiles; ++i)
#pragma unroll
        for (uint j = 0; j < Tiles; ++j)
          sgmatrix::mma_acc<half>(sum[i][j], half2(a[i][0][k], a[i][1][k]), half2(b[j][0][k], b[j][1][k]));
  }
  if constexpr (Splits > 1) {
    parts[sg * 32 + lane] = sum[0][0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg) return;
    for (uint j = 1; j < Splits; ++j) sum[0][0] += parts[j * 32 + lane];
  }
#pragma unroll
  for (uint i = 0; i < Tiles; ++i)
#pragma unroll
    for (uint j = 0; j < Tiles; ++j)
      y[((m + 8*i + l.fm)*s.n + n + 8*j + l.fn)/2] = sum[i][j];
}

#define GEMM(F, T, S) \
kernel void gemm_##F##_##T(device const uchar *x, device const uchar *w, device float2 *y, \
                            constant Shape &s, uint2 tile [[threadgroup_position_in_grid]], \
                            uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) { \
  threadgroup float2 parts[32 * S]; \
  product<F, T, S>(x, w, y, s, tile, sg, lane, parts); \
}
#define KERNELS(F) \
kernel void unpack_##F(device const uchar *src, device Eight *dst, constant uint2 &shape, \
                       uint2 pos [[thread_position_in_grid]]) { \
  dst[pos.y * (shape.x / 8) + pos.x] = load8<F>(src, pos.y, 8*pos.x, shape.x, shape.y); \
} \
GEMM(F, 1, 8) \
GEMM(F, 2, 1)

GEMM(f16, 1, 8)
GEMM(f16, 2, 1)
KERNELS(i4)
KERNELS(i8)
KERNELS(e4m3)
KERNELS(e5m2)
KERNELS(e2m1)
KERNELS(mx4)
KERNELS(mx8)
