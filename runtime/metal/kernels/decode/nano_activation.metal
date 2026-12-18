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
  // Match roundBfloat16 before ReLU. Keep NaNs out of the block maximum
  // and restore their quieted payloads after quantization.
  const uint bits = as_type<uint>(x[i]);
  const uint bf = (bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16;
  const float z = as_type<float>(bf <= 0x7f80u ? bf << 16 : 0u);
  float a = 16.0f * precise::tanh(z / 16.0f);
  if (expert) a = float(bfloat(a));

  // Carry squares scaled by 2^64 so Metal cannot flush BF16 subnormals.
  // Below the first normal their spacing in these units is 2^(-133 + 64).
  a *= 0x1p32f;
  const float square = a * a;
  const float v = square < 0x1p-62f ? rint(square * 0x1p69f) * 0x1p-69f : float(bfloat(square));

  // 448 = 0.875 * 2^9. The smallest covering scale has exponent
  // peak_exp - 9 (+1 above 0.875). E4M3 spacing bottoms out at scale * 2^-9.
  int peak_exp, value_exp;
  const float mantissa = frexp(simd_max(v), peak_exp);
  frexp(v, value_exp);
  const int step = max(value_exp - 4, peak_exp - 18 + int(mantissa > 0.875f));
  const float q = ldexp(rint(ldexp(v, -step)), step);
  const ushort result = q < 0x1p-62f ? ushort(q * 0x1p69f) : ushort((as_type<uint>(q) >> 16) - (64 << 7));
  y[i] = (bf & 0x7fffu) > 0x7f80u ? ushort(bf | 0x40u) : result;
}
