// Run from the repository root with the production metallib next to splash.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <bit>
#include <chrono>
#include <numeric>
#include <random>
#include <thread>
#include <vector>

using Buffer = id<MTLBuffer>;
using Encoder = id<MTLComputeCommandEncoder>;
constexpr size_t MiB = 1 << 20;
int main(int argc, char **argv) {
  @autoreleasepool {
    if (argc != 2 && argc != 3)
      return 2;
    const bool cpu = argc == 3;
    auto dev = MTLCreateSystemDefaultDevice();
    auto queue = [dev newCommandQueue];
    NSError *error = nil;
    for (id<MTLCounterSet> set in dev.counterSets)
      for (id<MTLCounter> c in set.counters)
        fprintf(stderr, "%s %s\n", set.name.UTF8String, c.name.UTF8String);
    auto alloc = [&](size_t n) { return [dev newBufferWithLength:n options:MTLResourceStorageModeShared]; };
    auto lib = [dev newLibraryWithURL:[NSURL fileURLWithPath:@(argv[1])] error:&error];
    auto prod = [dev newLibraryWithURL:[NSURL fileURLWithPath:@"build/splash.metallib"] error:&error];
    auto pipeline = [&](id<MTLLibrary> library, NSString *name) {
      auto ps = [dev newComputePipelineStateWithFunction:[library newFunctionWithName:name] error:&error];
      if (!ps) {
        NSLog(@"%@", error);
        exit(1);
      }
      return ps;
    };
    auto submit = [&](auto encode) {
      auto cmd = [queue commandBuffer];
      encode(cmd);
      [cmd commit];
      [cmd waitUntilCompleted];
      if (cmd.error) {
        NSLog(@"%@", cmd.error);
        exit(1);
      }
      return 1e3 * (cmd.GPUEndTime - cmd.GPUStartTime);
    };
    auto measure = [&](auto encode) {
      return submit([&](id<MTLCommandBuffer> cmd) {
        auto enc = [cmd computeCommandEncoder];
        encode(enc);
        [enc endEncoding];
      });
    };
    std::mt19937 rng(872);
    auto src = alloc(512 * MiB), dst = alloc(MiB);
    auto data = static_cast<unsigned *>(src.contents);
    for (unsigned j = 0; j < src.length / 4; ++j)
      data[j] = rng();
    auto scan = pipeline(lib, @"scan"), chase = pipeline(lib, @"chase");
    auto read = [&](Encoder enc, unsigned blocks, unsigned groups, size_t offset = 0) {
      [enc setComputePipelineState:scan];
      [enc setBuffer:src offset:offset atIndex:0];
      [enc setBuffer:dst offset:0 atIndex:1];
      [enc setBytes:&blocks length:4 atIndex:2];
      [enc dispatchThreadgroups:MTLSizeMake(groups, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    };
    puts("test,kib,variant,iteration,ms");
    std::vector<unsigned> sizes = {1,    2,    4,    8,    16,   32,   64,   96,   128,  160, 192, 224,
                                   256,  320,  384,  448,  512,  576,  640,  704,  768,  832, 896, 960,
                                   1024, 1152, 1280, 1536, 1792, 2048, 3072, 4096, 6144, 8192};
    for (int rep = -1; !cpu && rep < 7; ++rep) {
      std::shuffle(sizes.begin(), sizes.end(), rng);
      for (auto blocks : sizes) {
        double ms = measure([&](Encoder enc) { read(enc, blocks, 8192); });
        unsigned expected = 0;
        for (unsigned j = 0; j < 16; ++j)
          for (unsigned i = 0; i < 128; ++i)
            expected += data[(8191 % blocks) * 16384 + j * 1024 + i];
        if (((unsigned *)dst.contents)[8191 * 8] != expected)
          return 3;
        printf("scan,%u,512MiB,%d,%.7f\n", blocks * 64, rep, ms);
      }
    }
    // Rotate disjoint 4 MiB GEMVs to control reuse distance at fixed work.
    auto gemv = pipeline(prod, @"nano_gemv_bf16");
    auto x = alloc(8192), y = alloc(MiB);
    std::fill_n((uint16_t *)x.contents, 4096, 0x3f80);
    for (unsigned i = 0; i < src.length / 4; ++i)
      data[i] = (rng() & 0x807f807f) | 0x3f003f00;
    auto project = [&](Encoder enc, unsigned n, unsigned k, size_t offset) {
      [enc setComputePipelineState:gemv];
      [enc setBuffer:x offset:0 atIndex:0];
      [enc setBuffer:src offset:offset atIndex:1];
      [enc setBuffer:y offset:0 atIndex:2];
      [enc setBytes:&k length:4 atIndex:3];
      [enc dispatchThreadgroups:MTLSizeMake(n / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    };
    std::vector<unsigned> counts = {1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11, 12, 13,
                                    14, 15, 16, 18, 20, 24, 28, 32, 48, 64, 96, 128};
    for (int rep = -1; !cpu && rep < 6; ++rep) {
      std::shuffle(counts.begin(), counts.end(), rng);
      for (auto count : counts) {
        auto ms = measure([&](Encoder enc) {
          for (unsigned i = 0; i < 128; ++i)
            project(enc, 1024, 2048, (i % count) * 4 * MiB);
        });
        if (!std::isfinite(*(float *)y.contents))
          return 4;
        printf("rotate,%u,4MiB,%d,%.7f\n", count * 4096, rep, ms);
      }
    }
    // Prime the same 16 MiB, stream an independent range, time a single
    // revisit with encoder timestamps. Keep all three phases on the GPU.
    auto desc = [MTLCounterSampleBufferDescriptor new];
    for (id<MTLCounterSet> set in dev.counterSets)
      if ([set.name isEqualToString:MTLCommonCounterSetTimestamp])
        desc.counterSet = set;
    desc.sampleCount = 2;
    desc.storageMode = MTLStorageModeShared;
    auto stamps = [dev newCounterSampleBufferWithDescriptor:desc error:&error];
    if (!stamps)
      return 5;
    std::vector<unsigned> evict = {0, 1, 2, 4, 8, 12, 16, 20, 24, 28, 32, 40, 48, 56, 64, 80, 96, 128, 192, 256};
    if (cpu)
      evict = {4, 16, 32, 48, 64, 96, 128, 256};
    uint64_t check = 0;
    for (int rep = -1; rep < (cpu ? 9 : 15); ++rep) {
      std::shuffle(evict.begin(), evict.end(), rng);
      for (auto mb : evict) {
        auto visit = [&](id<MTLCommandBuffer> cmd) {
          auto pass = [MTLComputePassDescriptor computePassDescriptor];
          pass.sampleBufferAttachments[0].sampleBuffer = stamps;
          pass.sampleBufferAttachments[0].startOfEncoderSampleIndex = 0;
          pass.sampleBufferAttachments[0].endOfEncoderSampleIndex = 1;
          auto enc = [cmd computeCommandEncoderWithDescriptor:pass];
          read(enc, 256, 256);
          [enc endEncoding];
        };
        auto record = [&](const char *name) {
          NSData *bytes = [stamps resolveCounterRange:NSMakeRange(0, 2)];
          auto t = static_cast<const MTLCounterResultTimestamp *>(bytes.bytes);
          if (!t || t[1].timestamp <= t[0].timestamp)
            exit(6);
          printf("%s,%u,16MiB,%d,%.7f\n", name, mb * 1024, rep, (t[1].timestamp - t[0].timestamp) * 1e-6);
        };
        if (cpu) {
          // Offset 128 MiB lies outside the GPU probe. Alternate two
          // ranges so the CPU need not hit the same lines every trial.
          using Clock = std::chrono::steady_clock;
          auto stream = [&] {
            auto ptr = data + (128 + (rep & 1) * 64) * MiB / 4;
            uint64_t sum = 0;
            for (size_t j = 0; j < mb * MiB / 4; j += 16)
              sum += ptr[j];
            check += sum;
          };
          measure([&](Encoder enc) { read(enc, 256, 256); });
          auto start = Clock::now();
          stream();
          auto duration = Clock::now() - start;
          submit(visit);
          record("cpu");
          measure([&](Encoder enc) { read(enc, 256, 256); });
          std::this_thread::sleep_for(duration);
          submit(visit);
          record("idle");
        } else {
          submit([&](id<MTLCommandBuffer> cmd) {
            auto enc = [cmd computeCommandEncoder];
            read(enc, 256, 256);
            if (mb)
              read(enc, 16 * mb, 16 * mb, 16 * MiB);
            [enc endEncoding];
            visit(cmd);
          });
          record("evict");
        }
      }
    }
    if (cpu) {
      fprintf(stderr, "checksum %llu\n", check);
      return 0;
    }
    fflush(stdout);
    // Single random cycle, including every node. The extra 17 hops
    // leave a nontrivial result even for a whole number of laps.
    for (unsigned kb :
         {1,    2,    4,    8,    16,   24,   32,   48,    64,    96,    128,   192,   256,   384,   512,   768,
          1024, 1536, 2048, 3072, 4096, 6144, 8192, 12288, 16384, 24576, 32768, 49152, 65536, 98304, 131072}) {
      unsigned n = kb * 8, steps = std::max(n, 32768u) + 17;
      std::vector<unsigned> order(n);
      std::iota(order.begin(), order.end(), 0);
      std::shuffle(order.begin() + 1, order.end(), rng);
      for (unsigned j = 0; j < n; ++j)
        data[32 * order[j]] = 32 * order[(j + 1) % n];
      for (int rep = -1; rep < 3; ++rep) {
        auto ms = measure([&](Encoder enc) {
          [enc setComputePipelineState:chase];
          [enc setBuffer:src offset:0 atIndex:0];
          [enc setBuffer:dst offset:0 atIndex:1];
          [enc setBytes:&steps length:4 atIndex:2];
          [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
        });
        if (*(unsigned *)dst.contents != 32 * order[steps % n])
          return 7;
        printf("chase,%u,%u,%d,%.7f\n", kb, steps, rep, ms);
      }
    }
  }
}
