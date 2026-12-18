#include <metal_stdlib>
using namespace metal;

// Finite E4M3FN codes times UE8M0, exact where the result fits binary16.
kernel void expand_x(device uchar *in, device uchar *scale, device half *out,
                     uint i [[thread_position_in_grid]]) {
    ushort c = in[i];
    half v = as_type<half>(ushort(((c & 127) << 7) | ((c & 128) << 8)));
    out[i] = half(ldexp(float(v), int(scale[i/32])-119));
}

// Widen E2M1 into E4M3FN without changing block scales.
kernel void widen_w(device uchar *in, device uchar2 *out, uint i [[thread_position_in_grid]]) {
    constexpr uchar codes[] = {0,48,56,60,64,68,72,76,128,176,184,188,192,196,200,204};
    uchar c=in[i];
    out[i]=uchar2(codes[c & 15],codes[c >> 4]);
}
