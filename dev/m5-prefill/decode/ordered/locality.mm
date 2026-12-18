#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <bit>
#include <cmath>
#include <random>
#include <vector>

using Encoder = id<MTLComputeCommandEncoder>;
constexpr size_t MiB = 1 << 20;
int main() {
  @autoreleasepool {
    auto dev = MTLCreateSystemDefaultDevice();
    auto queue = [dev newCommandQueue];
    NSError *error = nil;
    auto lib = [dev newLibraryWithURL:[NSURL fileURLWithPath:@"build/splash.metallib"] error:&error];
    auto pipeline = [&](NSString *name) {
      auto ps = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:name] error:&error];
      if (!ps) {
        NSLog(@"%@", error);
        exit(1);
      }
      return ps;
    };
    auto alloc = [&](size_t n) { return [dev newBufferWithLength:n options:MTLResourceStorageModeShared]; };
    auto measure = [&](auto encode, bool concurrent = false) {
      auto cmd = [queue commandBuffer];
      auto enc =
          [cmd computeCommandEncoderWithDispatchType:concurrent ? MTLDispatchTypeConcurrent : MTLDispatchTypeSerial];
      encode(enc);
      [enc endEncoding];
      [cmd commit];
      [cmd waitUntilCompleted];
      if (cmd.error) {
        NSLog(@"%@", cmd.error);
        exit(1);
      }
      return 1e3 * (cmd.GPUEndTime - cmd.GPUStartTime);
    };
    auto gemv = pipeline(@"nano_gemv_bf16"), w1 = pipeline(@"nano_bank");
    auto score = pipeline(@"nano_index_scores"), select = pipeline(@"nano_select");
    std::mt19937 rng(914);
    auto dense = alloc(512 * MiB), bank = alloc(16 * 10 * 4096 * 768 / 32 * 17);
    auto x = alloc(3072 * 2), latent = alloc(768 * 2), ids = alloc(16 * 10 * 4);
    auto y = alloc(16 * 18528 * 4), z = alloc(16 * 40960 * 4);
    for (auto buf : {dense, x, latent})
      for (size_t j = 0; j < buf.length / 2; ++j)
        ((uint16_t *)buf.contents)[j] = std::bit_cast<unsigned>(float(int(rng() % 8192) - 4096) / 997.f) >> 16;
    for (unsigned j = 0; j < 160; ++j) {
      ((unsigned *)ids.contents)[j] = j;
      auto p = (uint8_t *)bank.contents + j * (4096 * 768 / 32 * 17);
      for (unsigned i = 0; i < 4096 * 768 / 2; ++i)
        p[i] = rng();
      for (unsigned i = 0; i < 4096 * 768 / 32; ++i)
        p[4096 * 768 / 2 + i] = 121 + rng() % 8;
    }
    puts("test,size,variant,iteration,ms");
    auto project = [&](Encoder enc, unsigned i, unsigned n) {
      const unsigned k = 3072;
      [enc setComputePipelineState:gemv];
      [enc setBuffer:x offset:0 atIndex:0];
      [enc setBuffer:dense offset:size_t(i) * n * k * 2 atIndex:1];
      [enc setBuffer:y offset:i * 18528 * 4 atIndex:2];
      [enc setBytes:&k length:4 atIndex:3];
      [enc dispatchThreadgroups:MTLSizeMake(n / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    };
    auto expert = [&](Encoder enc, unsigned i) {
      const unsigned k = 768;
      [enc setComputePipelineState:w1];
      [enc setBuffer:latent offset:0 atIndex:0];
      [enc setBuffer:bank offset:0 atIndex:1];
      [enc setBuffer:z offset:i * 40960 * 4 atIndex:2];
      [enc setBuffer:ids offset:i * 40 atIndex:3];
      [enc setBytes:&k length:4 atIndex:4];
      [enc dispatchThreadgroups:MTLSizeMake(128, 10, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    };
    // Close each pair with a barrier. Mode 2 also serializes the pair.
    for (unsigned n : {3072, 18528}) {
      unsigned reps = n == 3072 ? 16 : 4;
      std::vector<unsigned char> expectedY, expectedZ;
      for (int rep = -1; rep < 10; ++rep) {
        for (int i = 0; i < 5; ++i) {
          const int mode = rep < 0 ? i : (i + rep) % 5;
          if (mode >= 2) {
            memset(y.contents, 0xff, y.length);
            memset(z.contents, 0xff, z.length);
          }
          const double ms = measure(
              [&](Encoder enc) {
                for (unsigned t = 0; t < reps; ++t) {
                  if (mode == 4)
                    expert(enc, t);
                  if (mode != 1)
                    project(enc, t, n);
                  if (mode == 2)
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                  if (mode != 0 && mode != 4)
                    expert(enc, t);
                  [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                }
              },
              true);
          if (mode == 2 && rep < 0) {
            for (unsigned t = 0; t < reps; ++t) {
              for (unsigned j = 0; j < n; ++j)
                if (!std::isfinite(((float *)y.contents)[t * 18528 + j])) return 2;
              for (unsigned j = 0; j < 40960; ++j)
                if (!std::isfinite(((float *)z.contents)[t * 40960 + j])) return 2;
            }
            expectedY.assign((uint8_t *)y.contents, (uint8_t *)y.contents + y.length);
            expectedZ.assign((uint8_t *)z.contents, (uint8_t *)z.contents + z.length);
          }
          if (mode >= 3 &&
              (memcmp(expectedY.data(), y.contents, y.length) || memcmp(expectedZ.data(), z.contents, z.length)))
            return 3;
          printf("pair,%u,%d,%d,%.7f\n", n, mode, rep, ms / reps);
        }
      }
    }
    fflush(stdout);
    // Rebase each query stripe, using a position adjusted by exactly its
    // starting row. Each variant keeps the same causal limits and all IDs.
    constexpr unsigned rows = 256;
    for (unsigned n : {32768, 131072, 262144, 524288}) {
      @autoreleasepool {
        auto q = alloc(rows * 1024), k = alloc(n * 256), weights = alloc(rows * 16);
        auto scores = alloc(size_t(rows) * n * 4), selected = alloc(rows * 8192);
        for (auto buf : {q, k})
          for (size_t i = 0; i < buf.length / 2; ++i)
            ((uint16_t *)buf.contents)[i] = std::bit_cast<unsigned>(float(int(rng() % 8192) - 4096) / 997.f) >> 16;
        for (unsigned i = 0; i < rows * 4; ++i)
          ((float *)weights.contents)[i] = (int(rng() % 31) - 15) / 13.f;
        std::vector<unsigned> stripes = {256, 128, 64, 32, 16, 8};
        std::vector<unsigned> reference;
        for (int rep = -1; rep < 6; ++rep) {
          if (rep >= 0)
            std::shuffle(stripes.begin(), stripes.end(), rng);
          for (auto size : stripes) {
            memset(selected.contents, 0xff, selected.length);
            const auto ms = measure([&](Encoder enc) {
              for (unsigned r = 0; r < rows; r += size) {
                unsigned pos[] = {n - rows + r, size};
                [enc setComputePipelineState:score];
                [enc setBuffer:q offset:r * 1024 atIndex:0];
                [enc setBuffer:k offset:0 atIndex:1];
                [enc setBuffer:weights offset:r * 16 atIndex:2];
                [enc setBytes:pos length:8 atIndex:3];
                [enc setBuffer:scores offset:0 atIndex:4];
                [enc setBytes:&n length:4 atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(n / 32, 1, size / 8) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                [enc setComputePipelineState:select];
                [enc setBuffer:scores offset:0 atIndex:0];
                [enc setBytes:pos length:8 atIndex:1];
                [enc setBuffer:selected offset:r * 8192 atIndex:2];
                [enc setBytes:&n length:4 atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, size) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
              }
            });
            auto out = (unsigned *)selected.contents;
            if (reference.empty())
              reference.assign(out, out + rows * 2048);
            if (memcmp(reference.data(), out, selected.length))
              return 4;
            printf("stripe,%u,%u,%d,%.7f\n", n, size, rep, ms);
          }
        }
      }
    }
  }
}
