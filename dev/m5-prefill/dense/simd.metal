#include <metal_stdlib>
using namespace metal;

// Four SIMD groups, each owning 32x32 outputs in 16 fragments.
kernel void bench(device LEFT *x [[buffer(0)]], device RIGHT *w [[buffer(1)]],
                  device OUT *y [[buffer(2)]], constant int3 &dims [[buffer(3)]],
                  uint2 g [[threadgroup_position_in_grid]], ushort s [[simdgroup_index_in_threadgroup]]) {
    int m = g.y*64 + (s/2)*32, n = g.x*64 + (s%2)*32;
    simdgroup_matrix<OUT,8,8> c[4][4];
    for (int i=0; i<4; ++i)
        for (int j=0; j<4; ++j) c[i][j] = make_filled_simdgroup_matrix<OUT,8,8>(OUT(0));
    for (int k=0; k<dims.z; k+=8) {
        simdgroup_matrix<LEFT,8,8> a[4];
        simdgroup_matrix<RIGHT,8,8> b[4];
        for (int i=0; i<4; ++i) {
            simdgroup_load(a[i], x+(m+i*8)*dims.z+k, dims.z);
            simdgroup_load(b[i], w+(n+i*8)*dims.z+k, dims.z, ulong2(0), true);
        }
        for (int i=0; i<4; ++i)
            for (int j=0; j<4; ++j) simdgroup_multiply_accumulate(c[i][j],a[i],b[j],c[i][j]);
    }
    for (int i=0; i<4; ++i)
        for (int j=0; j<4; ++j) simdgroup_store(c[i][j], y+(m+i*8)*dims.y+n+j*8, dims.y);
}
