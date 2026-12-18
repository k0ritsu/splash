#include <metal_stdlib>
#include <metal_simdgroup_matrix>

using namespace metal;

kernel void probe(device const LEFT *a, device const RIGHT *b, device DEST *c) {
    simdgroup_matrix<LEFT, 8, 8> x;
    simdgroup_matrix<RIGHT, 8, 8> y;
    simdgroup_matrix<DEST, 8, 8> z;
    simdgroup_load(x, a);
    simdgroup_load(y, b, 8, ulong2(0), true);
    simdgroup_load(z, c);
    simdgroup_multiply_accumulate(z, x, y, z);
    simdgroup_store(z, c);
}
