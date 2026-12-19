// One code or a pair with a shared scale gives an exact FP32 sum
// independent of the order in which the GPU combines partial sums.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <bit>
#include <cmath>
#include <random>
#include <vector>

static float decode(unsigned code, bool fp4) {
  constexpr float magnitudes[] = {0, .5f, 1, 1.5f, 2, 3, 4, 6};
  if (fp4) return (code & 8 ? -1.f : 1.f) * magnitudes[code & 7];
  const int e = (code >> 3) & 15, f = code & 7;
  return (code & 128 ? -1.f : 1.f) * (e ? std::ldexp(float(8 + f), e - 10) : std::ldexp(float(f), -9));
}

int main() {
  @autoreleasepool {
    auto device = MTLCreateSystemDefaultDevice();
    auto queue = [device newCommandQueue];
    NSError *error = nil;
    auto library = [device newLibraryWithURL:[NSURL fileURLWithPath:@"build/splash.metallib"] error:&error];
    auto alloc = [&](size_t bytes) { return [device newBufferWithLength:bytes options:MTLResourceStorageModeShared]; };
    std::mt19937 rng(497);
    for (auto [k, fp4] : {std::pair{768u, true}, {4096u, true}, {3072u, false}, {4096u, false}, {12288u, false}}) {
      const unsigned n = fp4 ? 4096 * 768 / k : 512;
      const unsigned bytes = n * k / (fp4 ? 2 : 1);
      auto x = alloc(k * 2), w = alloc(bytes + n * k / 32), y = alloc(n * 4), idBuffer = alloc(4);
      auto weights = static_cast<uint8_t *>(w.contents);
      memset(weights, 0, bytes);
      memset(weights + bytes, 127, n * k / 32);
      memset(y.contents, 0xff, n * 4);
      *static_cast<unsigned *>(idBuffer.contents) = 0;
      std::vector<float> input(k), expected(n);
      for (unsigned j = 0; j < k; ++j) {
        input[j] = rng() & 1 ? 1.f : -1.f;
        static_cast<uint16_t *>(x.contents)[j] = std::bit_cast<unsigned>(input[j]) >> 16;
      }
      for (unsigned r = 0; r < n; ++r) {
        const unsigned col = rng() % k;
        // Cover all 256 pairs, including a negative low nibble next to zero.
        // Keep single-code rows to catch errors that cancel within a pair.
        if (fp4 && r < 256) {
          const unsigned j = col & ~4u, i = r * k + j;
          const unsigned shift = 4 * (j % 2);
          weights[i / 2] = (r & 15) << shift;
          weights[i / 2 + 2] = (r >> 4) << shift;
          expected[r] = input[j] * decode(r & 15, true) + input[j + 4] * decode(r >> 4, true);
          continue;
        }
        const unsigned i = r * k + col;
        const unsigned code = fp4 ? r % 16 : (r % 127) | ((r / 127 % 2) << 7);
        const int exponent = fp4 ? 120 + r % 15 : 10 + r % 237;
        if (fp4) weights[i / 2] = code << (4 * (i % 2));
        else weights[i] = code;
        weights[bytes + i / 32] = exponent;
        expected[r] = std::ldexp(input[col] * decode(code, fp4), exponent - 127);
      }
      auto fn = [library newFunctionWithName:fp4 ? @"nano_bank" : @"nano_gemv_mxfp8"];
      auto ps = [device newComputePipelineStateWithFunction:fn error:&error];
      if (!ps) { NSLog(@"%@", error); return 1; }
      auto cmd = [queue commandBuffer];
      auto enc = [cmd computeCommandEncoder];
      [enc setComputePipelineState:ps];
      unsigned index = 0;
      for (auto buffer : {x, w, y}) [enc setBuffer:buffer offset:0 atIndex:index++];
      if (fp4) [enc setBuffer:idBuffer offset:0 atIndex:index++];
      [enc setBytes:&k length:sizeof(k) atIndex:index];
      const bool w1 = k == 768;
      [enc dispatchThreadgroups:MTLSizeMake(n / (w1 ? 32 : 8), 1, 1)
          threadsPerThreadgroup:MTLSizeMake(w1 ? 128 : 256, 1, 1)];
      [enc endEncoding];
      [cmd commit];
      [cmd waitUntilCompleted];
      if (cmd.error) { NSLog(@"%@", cmd.error); return 1; }
      for (unsigned r = 0; r < n; ++r) {
        const float got = static_cast<float *>(y.contents)[r];
        if (got != expected[r]) {
          fprintf(stderr, "%s K=%u row=%u got %a expected %a\n", fn.name.UTF8String, k, r, got, expected[r]);
          return 1;
        }
      }
      printf("verified %s K=%u rows=%u\n", fn.name.UTF8String, k, n);
    }
  }
}
