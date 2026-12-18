#include "metal/kernels/common/nano_layout.h"
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include "metal/kernels/common/quant_formats.h"

using namespace metal;
using namespace mpp::tensor_ops;

namespace nano_tensor {
// dims = {prompt rows, outputs, inputs, unused}. All NemoChonk dense
// projections have K divisible by 128. Each group has four SIMD groups.
constant constexpr int M = 64, N = 64, K = 128;
using Shape = dextents<int, 2>;
using Matrix = tensor<device bfloat, Shape, tensor_inline>;
constant constexpr auto desc =
    matmul2d_descriptor(M, N, K, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
using Matmul = matmul2d<desc, execution_simdgroups<4>>;

template <class C>
inline void zero(thread C &c) {
#pragma unroll
  for (ushort i = 0; i < c.get_capacity(); ++i) c[i] = 0;
}

template <class C>
inline void store(thread C &c, device float *y, uint4 dims, uint m, uint n) {
#pragma unroll
  for (ushort i = 0; i < c.get_capacity(); ++i) {
    if (!c.is_valid_element(i)) continue;
    const auto ij = c.get_multidimensional_index(i);
    const uint row = m + ij[1], col = n + ij[0];
    if (row < dims.x && col < dims.y) y[ulong(row) * nano_layout::projection + col] = c[i];
  }
}
} // namespace nano_tensor

kernel void nano_tensor_bf16(device bfloat *x [[buffer(0)]], device bfloat *w [[buffer(1)]],
                             device float *y [[buffer(2)]], constant uint4 &dims [[buffer(3)]],
                             uint2 tile [[threadgroup_position_in_grid]]) {
  using namespace nano_tensor;
  constexpr int rows = 128;
  // Walk eight row tiles per weight tile. Leave the final short band
  // in grid order, with dynamic slices clipping the partial prompt.
  if ((tile.y | 7u) * rows < dims.x) {
    const uint linear = (tile.y % 8) * (dims.y / N) + tile.x;
    tile = uint2(linear / 8, (tile.y & ~7u) + linear % 8);
  }
  const uint m = tile.y * rows, n = tile.x * N;
  Matrix a(x, Shape{int(dims.z), int(dims.x)}, array<int, 2>{1, nano_layout::activation});
  Matrix b(w, Shape{int(dims.z), int(dims.y)});
  tensor<device float, Shape, tensor_inline> dst(y, Shape{int(dims.y), int(dims.x)},
                                                 array<int, 2>{1, nano_layout::projection});
  constexpr auto full = matmul2d_descriptor(rows, N, int(dynamic_extent), false, true, false,
                                            matmul2d_descriptor::mode::multiply);
  matmul2d<full, execution_simdgroups<4>> op;
  auto lhs = a.slice(0, m);
  auto rhs = b.slice(0, n);
  auto dest = dst.slice(n, m);
  op.run(lhs, rhs, dest);
}

// Each aligned vector stays within one 32-code scale block.
kernel void nano_expand_mxfp8(device const uint4 *weights, device bfloat4 *expanded,
                              constant uint &elements, uint i [[thread_position_in_grid]]) {
  auto scales = reinterpret_cast<device const uchar *>(weights) + elements;
  const float scale = quant_mxfp8_scale(scales[i / 2]);
  const uint4 packed = weights[i];
#pragma unroll
  for (uint j = 0; j < 4; ++j) expanded[i * 4 + j] = bfloat4(float4(quant_e4m3_word(packed[j])) * scale);
}

kernel void nano_tensor_mxfp8(device bfloat *x [[buffer(0)]], device uchar *w [[buffer(1)]],
                              device float *y [[buffer(2)]], constant uint4 &dims [[buffer(3)]],
                              uint2 tile [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  using namespace nano_tensor;
  const uint m = tile.y * M, n = tile.x * N;
  device uchar *scales = w + ulong(dims.y) * dims.z;
  Matmul op;
#if __METAL_VERSION__ >= 410
  // MPP accepts FP16 activations with block-scaled E4M3 weights.
  // Convert one input tile for all 64 outputs, keeping W packed.
  using Scale = tensor_blockwise<tensor_plane_scales, device metal_fp8_ue8m0_format, 32>;
  using Weights = tensor<device metal_fp8_e4m3_format, Shape, tensor_inline, Scale>;
  threadgroup half4 stage[M * K / 4];
  tensor<threadgroup half, Shape, tensor_inline> a(reinterpret_cast<threadgroup half *>(stage), Shape{K, M});
  Weights b(w, Shape{int(dims.z), int(dims.y)}, Scale(scales));
  auto c = op.get_destination_cooperative_tensor<decltype(a), Weights, float>();
  zero(c);
  for (uint k = 0; k < dims.z; k += K) {
#pragma unroll
    for (uint i = tid; i < M * K / 4; i += 128) {
      const uint row = m + i / (K / 4), col = k + (i % (K / 4)) * 4;
      stage[i] = row < dims.x ? half4(*reinterpret_cast<device bfloat4 *>(x + row * nano_layout::activation + col))
                              : half4(0);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto lhs = a.slice<K, M>(0, 0);
    if (n + N <= dims.y) {
      auto rhs = b.slice<K, N>(k, n);
      op.run(lhs, rhs, c);
    } else {
      auto rhs = b.slice<K, dynamic_extent>(k, n);
      op.run(lhs, rhs, c);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
#else
  // Metal 4.0 has no block-scaled tensors. Expand each weight once for
  // all 64 rows, with the same E4M3 and UE8M0 conversion as nano_gemv.
  threadgroup bfloat4 stage[N * K / 4];
  Matrix a(x, Shape{int(dims.z), int(dims.x)}, array<int, 2>{1, nano_layout::activation});
  tensor<threadgroup bfloat, Shape, tensor_inline> b(reinterpret_cast<threadgroup bfloat *>(stage), Shape{K, N});
  auto c = op.get_destination_cooperative_tensor<Matrix, decltype(b), float>();
  zero(c);
  for (uint k = 0; k < dims.z; k += K) {
#pragma unroll
    for (uint i = tid; i < N * K / 16; i += 128) {
      // Each aligned vector stays within one 32-code scale block.
      const uint col = n + i / (K / 16), offset = col * dims.z + k + (i % (K / 16)) * 16;
      uint4 packed = 0;
      float scale = 0;
      if (col < dims.y) {
        packed = *reinterpret_cast<device uint4 *>(w + offset);
        scale = quant_mxfp8_scale(scales[offset / 32]);
      }
#pragma unroll
      for (uint j = 0; j < 4; ++j) stage[4 * i + j] = bfloat4(float4(quant_e4m3_word(packed[j])) * scale);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto rhs = b.slice<K, N>(0, 0);
    if (m + M <= dims.x) {
      auto lhs = a.slice<K, M>(k, m);
      op.run(lhs, rhs, c);
    } else {
      auto lhs = a.slice<K, dynamic_extent>(k, m);
      op.run(lhs, rhs, c);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
#endif
  store(c, y, dims, m, n);
}
