// xcrun clang++ -std=c++20 -O2 -fobjc-arc -framework Metal -framework Foundation dev/tests/nemochonk_scores.mm -o /tmp/scores
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <bit>
#include <cmath>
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
    for (unsigned start : {2044u, 4095u, 65531u, 98298u, 131071u}) {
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
    // Exercise every radix refinement and overflow of the per-SIMD
    // candidate cache. The last row has the full model context.
    {
      constexpr unsigned stride = 1u << 20, rows = 4;
      auto scores = alloc(rows * stride * 4), ids = alloc(rows * 2048 * 4), pos = alloc(8);
      ((unsigned *)pos.contents)[0] = stride - rows;
      ((unsigned *)pos.contents)[1] = rows;
      auto s = (float *)scores.contents;
      for (unsigned i = 0; i < stride; ++i) {
        s[i] = i & 1 ? -0.f : 0.f;
        s[stride + i] = std::bit_cast<float>(0xbf800000u + (i * 533u % 1024));
        s[2 * stride + i] = i % 997 == 0 ? 1.f : -1.f;
        s[3 * stride + i] = float(i);
      }
      // Invisible values would outrank every legal key.
      for (unsigned r = 0; r < rows; ++r)
        for (unsigned i = stride - rows + r + 1; i < stride; ++i) s[r * stride + i] = 1e20f;
      auto cmd = [queue commandBuffer];
      auto ps = [device newComputePipelineStateWithFunction:[library newFunctionWithName:@"nano_select"] error:&error];
      if (!ps) { NSLog(@"%@", error); return 1; }
      auto enc = [cmd computeCommandEncoder];
      [enc setComputePipelineState:ps];
      [enc setBuffer:scores offset:0 atIndex:0];
      [enc setBuffer:pos offset:0 atIndex:1];
      [enc setBuffer:ids offset:0 atIndex:2];
      [enc setBytes:&stride length:4 atIndex:3];
      [enc dispatchThreadgroups:MTLSizeMake(1, 1, rows) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
      [enc endEncoding];
      [cmd commit];
      [cmd waitUntilCompleted];
      if (cmd.error) { NSLog(@"%@", cmd.error); return 1; }
      for (unsigned r = 0; r < rows; ++r) {
        std::vector<unsigned> order(stride - rows + r + 1);
        std::iota(order.begin(), order.end(), 0);
        const auto row = s + r * stride;
        std::partial_sort(order.begin(), order.begin() + 2048, order.end(), [&](unsigned a, unsigned b) {
          return row[a] == row[b] ? a < b : row[a] > row[b];
        });
        std::sort(order.begin(), order.begin() + 2048);
        if (!std::equal(order.begin(), order.begin() + 2048, (unsigned *)ids.contents + r * 2048)) {
          printf("long selection failed for row %u\n", r);
          return 1;
        }
      }
      printf("verified long ties, signed zeros and causal masking through %u\n", stride);
    }
    // One-row decode must keep the original score bits and chronological
    // selection, including partial chunks and the all-tied boundary.
    for (unsigned n : {2048u, 2049u, 32767u, 32768u, 131073u, 262144u, 1048575u, 1048576u}) {
      const unsigned stride = (n + 31) & ~31u, chunks = (stride + 2047) / 2048;
      auto pos = alloc(8), q = alloc(1024), k = alloc(stride * 256), weights = alloc(16);
      auto scores = alloc(stride * 4), reference = alloc(stride * 4);
      auto ids = alloc(8192), expected = alloc(8192), state = alloc((2 + chunks * 256) * 4);
      ((unsigned *)pos.contents)[0] = n - 1;
      ((unsigned *)pos.contents)[1] = 1;
      std::mt19937 gen(n);
      if (n < 1048575) {
        for (auto buf : {q, k})
          for (size_t j = 0; j < buf.length / 2; ++j)
            ((uint16_t *)buf.contents)[j] = std::bit_cast<unsigned>(float(int(gen() % 8192) - 4096) / 997.f) >> 16;
        for (int h = 0; h < 4; ++h) ((float *)weights.contents)[h] = (h - 1.5f) / 13.f;
      } else {
        for (unsigned i = 0; i < stride; ++i) {
          const float v = n == 1048576 ? (i & 1 ? -0.f : 0.f) : (i % 997 == 0 ? 1.f : -1.f);
          ((float *)scores.contents)[i] = ((float *)reference.contents)[i] = i < n ? v : 1e20f;
        }
      }
      auto cmd = [queue commandBuffer];
      auto run = [&](NSString *name, NSArray<id<MTLBuffer>> *buffers, unsigned groups, unsigned threads,
                     const unsigned *param = nullptr) {
        auto ps = [device newComputePipelineStateWithFunction:[library newFunctionWithName:name] error:&error];
        if (!ps) { NSLog(@"%@", error); exit(1); }
        auto enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:ps];
        unsigned i = 0;
        for (id<MTLBuffer> buf in buffers) [enc setBuffer:buf offset:0 atIndex:i++];
        if (param) [enc setBytes:param length:4 atIndex:i];
        [enc dispatchThreadgroups:MTLSizeMake(groups, 1, 1) threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
        [enc endEncoding];
      };
      if (n < 1048575) {
        run(@"nano_index_scores", @[q,k,weights,pos,reference], stride / 32, 32, &stride);
        run(@"nano_index_decode", @[q,k,weights,pos,scores], stride / 16, 32, &stride);
      }
      run(@"nano_select", @[reference,pos,expected], 1, 512, &stride);
      for (unsigned shift : {24u, 16u, 8u, 0u}) {
        run(@"nano_digit", @[scores,pos,state], chunks, 256, &shift);
        run(@"nano_cut", @[pos,state], 1, 256, &shift);
      }
      run(@"nano_count", @[scores,pos,state], chunks, 256);
      run(@"nano_scatter", @[scores,pos,state,ids], chunks, 256);
      [cmd commit];
      [cmd waitUntilCompleted];
      if (cmd.error) { NSLog(@"%@", cmd.error); return 1; }
      if (memcmp(reference.contents, scores.contents, n * 4) || memcmp(expected.contents, ids.contents, 8192)) {
        printf("decode mismatch at %u (scores=%d)\n", n, memcmp(reference.contents, scores.contents, n * 4));
        return 1;
      }
      printf("verified decode at %u\n", n);
    }
    // Compact the causal set on the CPU. Poison every omitted or future
    // value. Both Metal paths must reproduce a dense call on the compact KV.
    auto x = alloc(262144 * 4), cache = alloc(4128 * 512 * 2), compact = alloc(2048 * 512 * 2);
    auto selected = alloc(2048 * 4), pos = alloc(8), table = alloc(30001 * 8);
    auto scores = alloc(16 * 2048 * 4), out = alloc(4096 * 2);
    std::mt19937 gen(33);
    auto kv = (uint16_t *)cache.contents;
    auto keys = (unsigned *)selected.contents;
    auto randomValue = [&] { return float(int(gen() % 17) - 8) / 8.f; };
    for (unsigned j = 0; j < 4096; ++j) ((float *)x.contents)[j] = randomValue();
    std::fill_n(kv, 4128 * 512, uint16_t(0x4300));
    for (unsigned i = 0; i < 2048; ++i) {
      keys[i] = 2 * i + 1;
      for (unsigned j = 0; j < 512; ++j)
        ((uint16_t *)compact.contents)[i * 512 + j] = kv[keys[i] * 512 + j] =
            std::bit_cast<unsigned>(randomValue()) >> 16;
    }
    auto exp = (float *)table.contents;
    for (int i = -15000; i <= 15000; ++i) {
      double v = std::exp2(i / 128.);
      *exp++ = float(v);
      *exp++ = float(v - float(v));
    }
    for (bool fused : {false, true}) {
      std::vector<uint16_t> expected;
      for (bool sparse : {false, true}) {
        auto cmd = [queue commandBuffer];
        auto kvBuffer = sparse ? cache : compact;
        ((unsigned *)pos.contents)[0] = sparse ? 4095 : 2047;
        ((unsigned *)pos.contents)[1] = 1;
        auto dispatch = [&](NSString *name, NSArray<id<MTLBuffer>> *buffers, unsigned groups, unsigned threads) {
          auto ps = [device newComputePipelineStateWithFunction:[library newFunctionWithName:name] error:&error];
          if (!ps) { NSLog(@"%@", error); exit(1); }
          auto enc = [cmd computeCommandEncoder];
          [enc setComputePipelineState:ps];
          unsigned i = 0;
          for (id<MTLBuffer> buf in buffers) [enc setBuffer:buf offset:0 atIndex:i++];
          [enc dispatchThreadgroups:MTLSizeMake(groups, 1, 1) threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
          [enc endEncoding];
        };
        if (fused) {
          dispatch(@"nano_attention_fused", @[x,kvBuffer,pos,out,selected], 2, 32);
        } else {
          dispatch(@"nano_scores", @[x,kvBuffer,pos,scores,selected], 128, 256);
          dispatch(@"nano_attention", @[scores,kvBuffer,pos,out,table,selected], 16, 256);
        }
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.error) { NSLog(@"%@", cmd.error); return 1; }
        auto data = (uint16_t *)out.contents;
        if (!sparse) {
          expected.assign(data, data + 4096);
          std::fill_n(data, 4096, 0xffff);
        } else if (!std::equal(expected.begin(), expected.end(), data)) {
          printf("sparse gather failed (fused=%d)\n", fused);
          return 1;
        }
      }
      printf("verified sparse gather (fused=%d)\n", fused);
    }
  }
}
