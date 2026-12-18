#pragma once
#import <Metal/Metal.h>
#include <algorithm>
#include <bit>
#include <cmath>
#include <iostream>
#include <string>
#include <vector>
using namespace std;

static id<MTLDevice> gpu;
static id<MTLCommandQueue> queueGPU;
using Buffer = id<MTLBuffer>;
static Buffer alloc(size_t bytes) {
  auto buf = [gpu newBufferWithLength:bytes options:MTLResourceStorageModeShared];
  if (!buf)
    abort();
  return buf;
}

static unsigned hash32(unsigned x) {
  x ^= x >> 16;
  x *= 0x7feb352d;
  x ^= x >> 15;
  return x * 0x846ca68b;
}

struct Input {
  string type;
  bool mx;
  Buffer data, scale;
  unsigned seed;
  int bits;

  int value(int i) const { return int(hash32(i + seed) >> 30) - 2; }
  int exponent(int block) const {
    return int(hash32(block + seed) % 3) - (type == "i4" || type == "int8_t" ? 0 : 1);
  }
  float ref(int i) const {
    if (type == "float")
      return value(i) + (hash32(i + seed + 27) & 65535) / 65536.f;
    return ldexpf(value(i), mx ? exponent(i / 32) : 0);
  }

  Input(string name, int count, unsigned seed) : type(name), mx(name.starts_with("mx")), seed(seed) {
    if (mx)
      type.erase(0, 2);
    bits = type == "float"                      ? 32
           : type == "half" || type == "bfloat" ? 16
           : type == "i4" || type == "f4"       ? 4
                                                : 8;
    data = alloc(size_t(count) * bits / 8);
    scale = alloc(count / 32);
    auto p = (uint8_t *)data.contents;
    if (mx)
      for (int i = 0; i < count / 32; ++i)
        ((uint8_t *)scale.contents)[i] = 127 + exponent(i);
    // Codes for {-2,-1,0,1}. The FP encodings differ even for these exact inputs.
    static const uint8_t f4[] = {12, 10, 0, 2}, e4[] = {192, 184, 0, 56}, e5[] = {192, 188, 0, 60};
    if (type == "float")
      for (int i = 0; i < count; ++i)
        ((float *)p)[i] = ref(i);
    else if (type == "half")
      for (int i = 0; i < count; ++i)
        ((_Float16 *)p)[i] = value(i);
    else if (type == "bfloat")
      for (int i = 0; i < count; ++i)
        ((uint16_t *)p)[i] = bit_cast<uint32_t>(float(value(i))) >> 16;
    else if (bits == 4) {
      auto code = [&](int v) { return type == "i4" ? v & 15 : int(f4[v + 2]); };
      for (int i = 0; i < count; i += 2)
        p[i / 2] = code(value(i)) | (code(value(i + 1)) << 4);
    } else {
      for (int i = 0; i < count; ++i) {
        int v = value(i);
        p[i] = type == "e4" ? e4[v + 2] : type == "e5" ? e5[v + 2] : uint8_t(v);
      }
    }
  }
};
