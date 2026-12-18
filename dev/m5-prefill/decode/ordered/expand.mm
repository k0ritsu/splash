#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <bit>
#include <random>
#include <vector>

int main(int argc, char **argv) {
  @autoreleasepool {
    if (argc != 2)
      return 2;
    auto dev = MTLCreateSystemDefaultDevice();
    auto queue = [dev newCommandQueue];
    NSError *error = nil;
    auto prod = [dev newLibraryWithURL:[NSURL fileURLWithPath:@"build/splash.metallib"] error:&error];
    auto lib = [dev newLibraryWithURL:[NSURL fileURLWithPath:@(argv[1])] error:&error];
    auto pipeline = [&](id<MTLLibrary> library, NSString *name) {
      auto ps = [dev newComputePipelineStateWithFunction:[library newFunctionWithName:name] error:&error];
      if (!ps) {
        NSLog(@"%@", error);
        exit(1);
      }
      return ps;
    };
    auto alloc = [&](size_t n) { return [dev newBufferWithLength:n options:MTLResourceStorageModeShared]; };
    auto packed = pipeline(prod, @"nano_tensor_mxfp8"), dense = pipeline(prod, @"nano_tensor_bf16");
    auto expand = pipeline(lib, @"expand_band"), full = pipeline(prod, @"nano_expand_mxfp8");
    std::mt19937 rng(44);
    puts("n,k,rows,band,iteration,ms,different");
    for (auto [n, k] : {std::pair{4096u, 3072u}, {12288u, 3072u}, {3072u, 12288u}}) {
      @autoreleasepool {
        constexpr unsigned stride = 262144, activation = 40960;
        auto x = alloc(2048 * activation * 2), y = alloc(2048ull * stride * 4);
        auto w = alloc(n * k / 32 * 33), tmp = alloc(n * k * 2);
        for (unsigned r = 0; r < 2048; ++r)
          for (unsigned j = 0; j < k; ++j)
            ((uint16_t *)x.contents)[r * activation + j] =
                std::bit_cast<unsigned>(float(int(rng() % 2048) - 1024) / 512.f) >> 16;
        for (unsigned i = 0; i < n * k; ++i)
          ((uint8_t *)w.contents)[i] = rng() % 126 + (rng() % 2) * 128;
        for (unsigned i = 0; i < n * k / 32; ++i)
          ((uint8_t *)w.contents)[n * k + i] = 116 + rng() % 8;
        for (unsigned rows : {512, 2048}) {
          std::vector<unsigned> bands = {n, n / 2, n / 4, n / 8, 0};
          std::vector<float> reference(rows * n);
          for (int rep = -1; rep < 6; ++rep) {
            if (rep >= 0)
              std::shuffle(bands.begin(), bands.end(), rng);
            for (unsigned band : bands) {
              @autoreleasepool {
                if (rep < 0)
                  for (unsigned r = 0; r < rows; ++r)
                    memset((float *)y.contents + r * stride, 0xff, n * sizeof(float));
                auto cmd = [queue commandBuffer];
                auto enc = [cmd computeCommandEncoder];
                const unsigned width = band ? band : n;
                for (unsigned start = 0; start < n; start += width) {
                  if (band) {
                    const unsigned count = width * k;
                    [enc setComputePipelineState:band == n ? full : expand];
                    [enc setBuffer:w offset:start * k atIndex:0];
                    if (band == n) {
                      [enc setBuffer:tmp offset:0 atIndex:1];
                      [enc setBytes:&count length:4 atIndex:2];
                    } else {
                      [enc setBuffer:w offset:n * k + start * k / 32 atIndex:1];
                      [enc setBuffer:tmp offset:0 atIndex:2];
                    }
                    [enc dispatchThreadgroups:MTLSizeMake(count / (128 * 16), 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                  }
                  const unsigned dims[] = {rows, width, k, 0};
                  [enc setComputePipelineState:band ? dense : packed];
                  [enc setBuffer:x offset:0 atIndex:0];
                  [enc setBuffer:band ? tmp : w offset:0 atIndex:1];
                  [enc setBuffer:y offset:start * 4 atIndex:2];
                  [enc setBytes:dims length:16 atIndex:3];
                  [enc dispatchThreadgroups:MTLSizeMake(width / 64, rows / (band ? 128 : 64), 1)
                      threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }
                [enc endEncoding];
                [cmd commit];
                [cmd waitUntilCompleted];
                if (cmd.error) {
                  NSLog(@"%@", cmd.error);
                  return 1;
                }
                unsigned different = 0;
                if (rep < 0) {
                  for (unsigned r = 0; r < rows; ++r) {
                    const auto src = (float *)y.contents + r * stride;
                    auto dst = reference.data() + r * n;
                    if (band == n)
                      std::copy_n(src, n, dst);
                    for (unsigned j = 0; j < n; ++j) {
                      if (!std::isfinite(src[j]))
                        return 2;
                      different += std::bit_cast<unsigned>(src[j]) != std::bit_cast<unsigned>(dst[j]);
                    }
                  }
                  if (different)
                    return 3;
                }
                printf("%u,%u,%u,%u,%d,%.7f,%d\n", n, k, rows, band, rep, 1e3 * (cmd.GPUEndTime - cmd.GPUStartTime),
                       rep < 0 ? int(different) : -1);
              }
            }
          }
        }
      }
    }
  }
}
