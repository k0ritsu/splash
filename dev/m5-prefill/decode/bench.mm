// clang++ -O3 -std=c++20 -fobjc-arc -framework Metal -framework Foundation bench.mm -o bench
// ./bench baseline.metallib candidate.metallib
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <bit>
#include <random>
#include <string_view>
#include <vector>

int main(int argc, char **argv) {
  @autoreleasepool {
    const bool selectionOnly = argc == 4 && std::string_view(argv[3]) == "--selection";
    if (argc != 3 && !selectionOnly) return 2;
    auto dev = MTLCreateSystemDefaultDevice();
    auto queue = [dev newCommandQueue];
    NSError *error = nil;
    auto alloc = [&](size_t n) { return [dev newBufferWithLength:n options:MTLResourceStorageModeShared]; };
    auto pipeline = [&](id<MTLLibrary> lib, NSString *name) {
      auto ps = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:name] error:&error];
      if (!ps) { NSLog(@"%@",error); exit(1); }
      return ps;
    };
    auto measure = [&](auto encode, unsigned repeat) {
      auto cmd = [queue commandBuffer];
      auto enc = [cmd computeCommandEncoder];
      for (unsigned i = 0; i < repeat; ++i) encode(enc);
      [enc endEncoding];
      [cmd commit];
      [cmd waitUntilCompleted];
      if (cmd.error) { NSLog(@"%@",cmd.error); exit(1); }
      return 1e3 * (cmd.GPUEndTime - cmd.GPUStartTime) / repeat;
    };
    const auto bandwidth = [&] {
      auto lib = [dev newLibraryWithSource:@R"(
        #include <metal_stdlib>
        using namespace metal;
        kernel void read_only(device const uint4 *src, device uint *out, uint i [[thread_position_in_grid]],
                              uint count [[threads_per_grid]]) {
          uint4 sum = 0;
          #pragma unroll
          for (uint j = 0; j < 32; ++j) sum += src[i + j * count];
          uint v = simd_sum(sum.x + sum.y + sum.z + sum.w);
          if (simd_is_first()) out[i / 32] = v;
        })" options:nil error:&error];
      auto read = pipeline(lib, @"read_only");
      const size_t bytes = 2ull << 30;
      auto src = alloc(bytes), out = alloc(bytes / 4096);
      auto data = (unsigned *)src.contents;
      for (unsigned i = 0; i < bytes / 4; ++i) data[i] = i * 2654435761u;
      for (int i = 0; i < 15; ++i) {
        double ms = measure([&](id<MTLComputeCommandEncoder> enc) {
          [enc setComputePipelineState:read];
          [enc setBuffer:src offset:0 atIndex:0];
          [enc setBuffer:out offset:0 atIndex:1];
          [enc dispatchThreadgroups:MTLSizeMake(bytes / 512 / 256,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
        }, 8);
        printf("read %d %.6f %.3f\n", i, ms, bytes / 1e6 / ms);
      }
      unsigned sum = 0;
      for (unsigned j = 0; j < 32; ++j)
        for (unsigned i = 0; i < 128; ++i) sum += data[j * (bytes / 128) + i];
      if (((unsigned *)out.contents)[0] != sum) exit(1);
    };
    if (!selectionOnly) bandwidth();
    auto old = pipeline([dev newLibraryWithURL:[NSURL fileURLWithPath:@(argv[1])] error:&error], @"nano_index_scores");
    auto next = pipeline([dev newLibraryWithURL:[NSURL fileURLWithPath:@(argv[2])] error:&error], @"nano_index_scores");
    std::mt19937 gen(879);
    const std::vector<unsigned> lengths = selectionOnly
        ? std::vector<unsigned>{32768, 65536, 98304, 131072, 262144, 524288, 1048576}
        : std::vector<unsigned>{32768, 131072, 262144};
    for (unsigned n : lengths) {
      @autoreleasepool {
        const unsigned rows = 256;
        auto q = alloc(rows * 1024), k = alloc(n * 256), weights = alloc(rows * 16), pos = alloc(8);
        auto a = alloc(rows * n * 4), b = alloc(rows * n * 4);
        for (auto buf : {q,k})
          for (size_t j = 0; j < buf.length / 2; ++j)
            ((uint16_t *)buf.contents)[j] = std::bit_cast<unsigned>(float(int(gen() % 8192) - 4096) / 997.f) >> 16;
        for (unsigned i = 0; i < rows * 4; ++i) ((float *)weights.contents)[i] = (int(gen() % 31) - 15) / 13.f;
        ((unsigned *)pos.contents)[0] = n - rows;
        ((unsigned *)pos.contents)[1] = rows;
        for (unsigned i = 0; i < (selectionOnly ? 12 : 24); ++i) {
          const bool candidate = (i ^ (i >> 1)) & 1;
          double ms = measure([&](id<MTLComputeCommandEncoder> enc) {
            [enc setComputePipelineState:candidate ? next : old];
            unsigned j = 0;
            for (auto buf : {q,k,weights,pos,candidate ? b : a}) [enc setBuffer:buf offset:0 atIndex:j++];
            [enc setBytes:&n length:4 atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(n / 32,1,rows / 8) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
          }, 3);
          printf("prefill %u %u %d %.6f\n", n, i, candidate, ms);
        }
        double peak = 0, squared = 0;
        size_t count = 0, changed = 0;
        for (unsigned r = 0; r < rows; ++r) {
          for (unsigned j = 0; j <= n - rows + r; ++j) {
            const size_t index = size_t(r) * n + j;
            const double delta = double(((float *)a.contents)[index]) - ((float *)b.contents)[index];
            if (!std::isfinite(delta)) return 1;
            peak = std::max(peak, std::abs(delta));
            squared += delta * delta;
            changed += delta != 0;
            ++count;
          }
        }
        printf("score_error %u %zu %zu %.9g %.9g\n", n, count, changed, peak, std::sqrt(squared / count));
        if (selectionOnly && changed) return 3;
        auto sel0 = pipeline([dev newLibraryWithURL:[NSURL fileURLWithPath:@(argv[1])] error:&error], @"nano_select");
        auto sel1 = pipeline([dev newLibraryWithURL:[NSURL fileURLWithPath:@(argv[2])] error:&error], @"nano_select");
        auto ids = alloc(rows * 8192), ref = alloc(rows * 8192);
        for (unsigned i = 0; i < (selectionOnly ? 12 : 24); ++i) {
          const bool candidate = (i ^ (i >> 1)) & 1;
          double ms = measure([&](id<MTLComputeCommandEncoder> enc) {
            [enc setComputePipelineState:candidate ? sel1 : sel0];
            [enc setBuffer:candidate ? b : a offset:0 atIndex:0];
            [enc setBuffer:pos offset:0 atIndex:1];
            [enc setBuffer:candidate ? ids : ref offset:0 atIndex:2];
            [enc setBytes:&n length:4 atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(1,1,rows) threadsPerThreadgroup:MTLSizeMake(512,1,1)];
          }, 3);
          printf("select %u %u %d %.6f\n", n, i, candidate, ms);
        }
        unsigned matches = 0, worst = 2048;
        for (unsigned r = 0; r < rows; ++r) {
          auto left = (unsigned *)ref.contents + r * 2048;
          auto right = (unsigned *)ids.contents + r * 2048;
          unsigned common = 0;
          for (unsigned j = 0; j < 2048; ++j)
            common += std::binary_search(left, left + 2048, right[j]);
          matches += common;
          worst = std::min(worst, common);
        }
        printf("selected %u %u %u %u\n", n, rows * 2048, matches, worst);
        if (selectionOnly) {
          if (memcmp(ref.contents, ids.contents, rows * 8192)) return 3;
          continue;
        }
        // Replay eight independent key planes. Reuse the same rounded
        // operands across the two engines, with no CPU work inside GPU time.
        auto target = [dev newLibraryWithURL:[NSURL fileURLWithPath:@(argv[2])] error:&error];
        if (![target newFunctionWithName:@"nano_digit"]) continue;
        auto score = pipeline(target, @"nano_index_decode");
        auto digit = pipeline(target, @"nano_digit"), cut = pipeline(target, @"nano_cut");
        auto countKeys = pipeline(target, @"nano_count"), scatter = pipeline(target, @"nano_scatter");
        const unsigned chunks = n / 2048;
        auto state = alloc(4 * (2 + chunks * 256)), planes = alloc(8 * k.length);
        for (int layer = 0; layer < 8; ++layer)
          memcpy((char *)planes.contents + layer * k.length, k.contents, k.length);
        ((unsigned *)pos.contents)[0] = n - 1;
        ((unsigned *)pos.contents)[1] = 1;
        for (unsigned i = 0; i < 24; ++i) {
          const bool candidate = (i ^ (i >> 1)) & 1;
          double ms = measure([&](id<MTLComputeCommandEncoder> enc) {
            for (unsigned layer = 0; layer < 8; ++layer) {
              auto scores = candidate ? b : a;
              [enc setComputePipelineState:candidate ? score : old];
              [enc setBuffer:q offset:layer * 1024 atIndex:0];
              [enc setBuffer:planes offset:layer * k.length atIndex:1];
              [enc setBuffer:weights offset:layer * 16 atIndex:2];
              [enc setBuffer:pos offset:0 atIndex:3];
              [enc setBuffer:scores offset:0 atIndex:4];
              [enc setBytes:&n length:4 atIndex:5];
              [enc dispatchThreadgroups:MTLSizeMake(n / (candidate ? 16 : 32),1,1)
                   threadsPerThreadgroup:MTLSizeMake(32,1,1)];
              if (!candidate) {
                [enc setComputePipelineState:sel0];
                [enc setBuffer:scores offset:0 atIndex:0];
                [enc setBuffer:pos offset:0 atIndex:1];
                [enc setBuffer:ref offset:8192 * layer atIndex:2];
                [enc setBytes:&n length:4 atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(512,1,1)];
                continue;
              }
              const auto dispatch = [&](id<MTLComputePipelineState> ps, unsigned groups) {
                [enc setComputePipelineState:ps];
                [enc dispatchThreadgroups:MTLSizeMake(groups,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
              };
              for (unsigned shift : {24u, 16u, 8u, 0u}) {
                [enc setBuffer:scores offset:0 atIndex:0];
                [enc setBuffer:pos offset:0 atIndex:1];
                [enc setBuffer:state offset:0 atIndex:2];
                [enc setBytes:&shift length:4 atIndex:3];
                dispatch(digit, chunks);
                [enc setBuffer:pos offset:0 atIndex:0];
                [enc setBuffer:state offset:0 atIndex:1];
                [enc setBytes:&shift length:4 atIndex:2];
                dispatch(cut, 1);
              }
              [enc setBuffer:scores offset:0 atIndex:0];
              [enc setBuffer:pos offset:0 atIndex:1];
              [enc setBuffer:state offset:0 atIndex:2];
              dispatch(countKeys, chunks);
              [enc setBuffer:ids offset:8192 * layer atIndex:3];
              dispatch(scatter, chunks);
            }
          }, 4);
          printf("decode %u %u %d %.6f\n", n, i, candidate, ms);
        }
        if (memcmp(ids.contents, ref.contents, 8 * 8192)) return 1;
      }
    }
  }
}
