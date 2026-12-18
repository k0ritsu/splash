#include "metal/kernels/common/nano_activation.h"
#include "metal/kernels/common/nano_layout.h"
#include <metal_stdlib>

using namespace metal;

// One SIMD group per 32-value MXFP8 block between NemoChonk's FFN projections.
kernel void nano_activation(device const float *x [[buffer(0)]],
                            device ushort *y [[buffer(1)]],
                            constant uint &expert [[buffer(2)]],
                            uint3 tid [[thread_position_in_grid]]) {
  const uint i = tid.x;
  x += tid.z * (expert ? nano_layout::activation : nano_layout::projection);
  y += tid.z * nano_layout::activation;
  y[i] = nano_activate_block(x[i], expert);
}
