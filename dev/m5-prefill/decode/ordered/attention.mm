#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <bit>
#include <cmath>
#include <random>
#include <vector>

int main(int argc, char **argv) {
  @autoreleasepool {
    if (argc != 2)
      return 2;
    auto dev = MTLCreateSystemDefaultDevice();
    auto queue = [dev newCommandQueue];
    NSError *error = nil;
    auto lib = [dev newLibraryWithURL:[NSURL fileURLWithPath:@(argv[1])] error:&error];
    auto alloc = [&](size_t n) { return [dev newBufferWithLength:n options:MTLResourceStorageModeShared]; };
    auto scores = alloc(16 * 2048 * 4), out = alloc(4096 * 2), table = alloc(30001 * 8), pos = alloc(8),
         ids = alloc(2048 * 4);
    constexpr unsigned rows = 262144;
    auto cache = alloc(rows * 1024);
    std::mt19937 rng(653);
    for (int i = -15000; i <= 15000; ++i) {
      auto dst = (float *)table.contents + 2 * (i + 15000);
      double v = std::exp2(i / 128.);
      dst[0] = v;
      dst[1] = v - dst[0];
    }
    ((unsigned *)pos.contents)[0] = rows - 1;
    ((unsigned *)pos.contents)[1] = 1;
    for (int i = 0; i < 16 * 2048; ++i)
      ((float *)scores.contents)[i] = (int(rng() % 2048) - 1024) / 512.f;
    for (unsigned i = 0; i < rows * 512; ++i)
      ((uint16_t *)cache.contents)[i] = std::bit_cast<unsigned>(float(int(rng() % 1024) - 512) / 128.f) >> 16;
    NSMutableArray *ps = [NSMutableArray array];
    for (auto name : {@"nano_attention", @"nano_attention_shared", @"nano_attention_prefetch"}) {
      auto p = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:name] error:&error];
      if (!p) {
        NSLog(@"%@", error);
        return 1;
      }
      [ps addObject:p];
      fprintf(stderr, "%s %zu bytes\n", name.UTF8String, p.staticThreadgroupMemoryLength);
    }
    puts("span,mode,iteration,ms");
    for (unsigned span : {2048u, 32768u, 262144u}) {
      for (unsigned j = 0; j < 2048; ++j)
        ((unsigned *)ids.contents)[j] = j * (span / 2048) + rng() % (span / 2048);
      std::vector<uint16_t> ref;
      for (int rep = -1; rep < 12; ++rep)
        for (int m = 0; m < 3; ++m) {
          const unsigned mode = rep < 0 ? m : (m + rep) % 3;
          memset(out.contents, 0xff, out.length);
          auto cmd = [queue commandBuffer];
          auto enc = [cmd computeCommandEncoder];
          [enc setComputePipelineState:ps[mode]];
          unsigned b = 0;
          for (auto buffer : {scores, cache, pos, out, table, ids})
            [enc setBuffer:buffer offset:0 atIndex:b++];
          for (int i = 0; i < 16; ++i)
            [enc dispatchThreadgroups:MTLSizeMake(16, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
          [enc endEncoding];
          [cmd commit];
          [cmd waitUntilCompleted];
          if (cmd.error)
            return 2;
          auto y = (uint16_t *)out.contents;
          if (ref.empty())
            ref.assign(y, y + 4096);
          if (!std::equal(ref.begin(), ref.end(), y))
            return 3;
          printf("%u,%u,%d,%.7f\n", span, mode, rep, 1e3 * (cmd.GPUEndTime - cmd.GPUStartTime) / 16);
        }
    }
  }
}
