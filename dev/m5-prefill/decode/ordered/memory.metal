#include <metal_stdlib>
using namespace metal;

// A group consumes 64 KiB. Consecutive groups cycle over the working set.
kernel void scan(device const uint4 *src, device uint *out, constant uint &blocks,
                 uint group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  src += (group % blocks) * 4096 + tid;
  uint4 sum = 0;
#pragma unroll
  for (uint j = 0; j < 16; ++j) sum += src[j * 256];
  const uint v = simd_sum(sum.x + sum.y + sum.z + sum.w);
  if (!(tid % 32)) out[group * 8 + tid / 32] = v;
}

// Exactly one dependent read per hop. Nodes are 128 bytes apart.
kernel void chase(device const uint *links, device uint *out, constant uint &steps) {
  uint i = 0;
  for (uint j = 0; j < steps; ++j) i = links[i];
  out[0] = i;
}

#include "metal/kernels/common/quant_formats.h"
// Same packed planes as nano_expand_mxfp8 with independent row offsets.
kernel void expand_band(device const uint4 *weights, device const uchar *scales, device bfloat4 *expanded,
                        uint i [[thread_position_in_grid]]) {
  const float scale = quant_mxfp8_scale(scales[i / 2]);
  const uint4 packed = weights[i];
#pragma unroll
  for (uint j = 0; j < 4; ++j) expanded[i * 4 + j] = bfloat4(float4(quant_e4m3_word(packed[j])) * scale);
}
