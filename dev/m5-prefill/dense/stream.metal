#include <metal_stdlib>
using namespace metal;
kernel void bench(device uint4 *src [[buffer(0)]], device uint4 *dst [[buffer(1)]],
                  uint i [[thread_position_in_grid]], uint count [[threads_per_grid]]) {
    uint4 sum = 0;
    #pragma unroll
    for (uint j=0; j<32; ++j) sum += src[i+j*count];
    dst[i] = sum;
}
