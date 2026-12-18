// xcrun clang++ -std=c++20 -O2 -fobjc-arc -framework Metal -framework Foundation dev/tests/nemochonk_scores.mm -o /tmp/scores
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <bit>
#include <numeric>
#include <random>
#include <vector>

// Integer-valued BF16 data keep every multiply and sum exact. This isolates
// lane permutations, signed head weights, partial tiles and causal selection.
int main() {
  @autoreleasepool {
    auto device = MTLCreateSystemDefaultDevice();
    NSError *error = nil;
    auto library = [device newLibraryWithURL:[NSURL fileURLWithPath:@"build/splash.metallib"] error:&error];
    auto queue = [device newCommandQueue];
    auto alloc = [&](size_t bytes) { return [device newBufferWithLength:bytes options:MTLResourceStorageModeShared]; };
    for (unsigned start : {2044u, 4095u, 65531u}) {
      const unsigned rows = 13, stride = (start + rows + 31) & ~31u;
      auto q = alloc(rows * 512 * 2), k = alloc(stride * 128 * 2), weights = alloc(rows * 4 * 4);
      auto pos = alloc(8), scores = alloc(rows * stride * 4), ids = alloc(rows * 2048 * 4);
      auto w = (float *)weights.contents;
      ((unsigned *)pos.contents)[0] = start;
      ((unsigned *)pos.contents)[1] = rows;
      std::mt19937 gen(start);
      for (auto buf : {q, k}) {
        auto dst = (uint16_t *)buf.contents;
        for (size_t j = 0; j < buf.length / 2; ++j)
          dst[j] = std::bit_cast<unsigned>(float(int(gen() % 17) - 8)) >> 16;
      }
      for (unsigned i = 0; i < rows * 4; ++i) w[i] = int(gen() % 11) - 5;
      auto cmd = [queue commandBuffer];
      auto run = [&](NSString *name, NSArray<id<MTLBuffer>> *buffers, unsigned x, unsigned z, unsigned threads) {
        auto pipeline = [device newComputePipelineStateWithFunction:[library newFunctionWithName:name] error:&error];
        if (!pipeline) { NSLog(@"%@", error); exit(1); }
        auto enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:pipeline];
        unsigned i = 0;
        for (id<MTLBuffer> buf in buffers) [enc setBuffer:buf offset:0 atIndex:i++];
        [enc setBytes:&stride length:4 atIndex:i];
        [enc dispatchThreadgroups:MTLSizeMake(x, 1, z) threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
        [enc endEncoding];
      };
      run(@"nano_index_scores", @[q,k,weights,pos,scores], stride / 32, (rows + 7) / 8, 32);
      run(@"nano_select", @[scores,pos,ids], 1, rows, 512);
      [cmd commit];
      [cmd waitUntilCompleted];
      if (cmd.error) { NSLog(@"%@", cmd.error); return 1; }
      auto queries = (uint16_t *)q.contents, keys = (uint16_t *)k.contents;
      auto get = [](const uint16_t *b, unsigned i) {
        return std::bit_cast<float>(unsigned(b[i]) << 16);
      };
      for (unsigned r = 0; r < rows; ++r) {
        const unsigned n = start + r + 1;
        std::vector<unsigned> order(n);
        std::iota(order.begin(), order.end(), 0);
        const auto s = (float *)scores.contents + r * stride;
        if (n > 2048) {
          for (unsigned i = 0; i < n; ++i) {
            float sum = 0;
            for (unsigned h = 0; h < 4; ++h) {
              float dot = 0;
              for (unsigned j = 0; j < 128; ++j)
                dot += get(queries, (r * 4 + h) * 128 + j) * get(keys, i * 128 + j);
              sum += w[r * 4 + h] * std::max(dot, 0.f);
            }
            if (s[i] != sum) { printf("score %u %u %g != %g\n", r, i, s[i], sum); return 1; }
          }
          std::stable_sort(order.begin(), order.end(), [&](unsigned a, unsigned b) { return s[a] > s[b]; });
          order.resize(2048);
          std::sort(order.begin(), order.end());
        }
        if (!std::equal(order.begin(), order.end(), (unsigned *)ids.contents + r * 2048)) {
          printf("selection failed at length %u\n", n);
          return 1;
        }
      }
      printf("verified %u through %u\n", start + 1, start + rows);
    }
  }
}
