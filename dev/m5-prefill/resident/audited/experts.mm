#include "../../dense/input.h"
#include "metal/kernels/common/nano_grouped.h"
#include <chrono>
#include <sys/file.h>
#include <thread>

static Buffer readData(const char *name, size_t bytes) {
  auto b = alloc(bytes);
  auto f = fopen(name, "rb");
  if (!f || fread(b.contents, 1, bytes, f) != bytes || fclose(f))
    abort();
  return b;
}

static Buffer schedule() {
  auto ids = readData("ids.bin", 10240 * 4);
  vector<vector<unsigned>> routes(512);
  for (unsigned r = 0; r < 10240; ++r)
    routes.at(static_cast<unsigned *>(ids.contents)[r]).push_back(r);
  vector<nano_grouped::Group> groups;
  for (unsigned i = 0; i < routes.size(); ++i) {
    auto &v = routes[i];
    for (unsigned j = 0; j < v.size(); j += 32) {
      for (unsigned t : {0, 16}) {
        unsigned n = v.size() > j + t ? min<unsigned>(32 - t, v.size() - j - t) : 0;
        nano_grouped::Group g{i, n, {}};
        if (n)
          copy_n(&v[j + t], min(n, 16u), g.routes);
        groups.push_back(g);
      }
    }
  }
  return [gpu newBufferWithBytes:groups.data()
                          length:groups.size() * sizeof(groups[0])
                         options:MTLResourceStorageModeShared];
}

// Compare after the same narrowing that nano_sum applies to the FP32 baseline.
static vector<uint16_t> result(Buffer output, bool first, bool compact) {
  auto bits = static_cast<uint16_t *>(output.contents);
  if (first || compact)
    return {bits, bits + 10240 * (first ? 4096 : 768)};
  vector<uint16_t> rounded;
  rounded.reserve(10240 * 768);
  for (unsigned r = 0; r < 1024; ++r)
    for (unsigned i = 0; i < 7680; ++i) {
      unsigned u = static_cast<unsigned *>(output.contents)[r * 40960 + i];
      rounded.push_back((u + 0x7fff + ((u >> 16) & 1)) >> 16);
    }
  return rounded;
}

int main(int argc, char **argv) {
  @autoreleasepool {
    int lock = open("/tmp/splash-m5-gpu.lock", O_RDWR | O_CREAT, 0600);
    if (argc != 3 || lock < 0 || flock(lock, LOCK_EX))
      return 1;
    gpu = MTLCreateSystemDefaultDevice();
    queueGPU = [gpu newCommandQueue];
    auto gs = schedule();
    auto y = alloc(1024 * 40960 * 4);
    for (bool first : {true, false}) {
      auto x = readData(first ? "x1.bin" : "x2.bin", 10240 * 4096 * 2);
      auto w = readData(first ? "w1.bin" : "w2.bin", 512 * 768 * 128 * 17);
      vector<uint16_t> reference;
      for (int pass = 0; pass < 3; ++pass) {
        this_thread::sleep_for(chrono::seconds(10));
        for (int index : {0, 1}) {
          bool candidate = (pass % 2) != index;
          bool compact = candidate && !first;
          NSError *err = nil;
          auto lib = [gpu newLibraryWithURL:[NSURL fileURLWithPath:@(argv[1 + candidate])] error:&err];
          auto fn = [lib newFunctionWithName:compact ? @"nano_w2_fast" : @"nano_mpp16"];
          auto p = [gpu newComputePipelineStateWithFunction:fn error:&err];
          if (!p || p.threadExecutionWidth != 32) {
            NSLog(@"%@", err);
            abort();
          }
          memset(y.contents, 0xff, y.length);
          printf("{\"projection\":%d,\"pass\":%d,\"candidate\":%d,\"warmups\":12,\"wall_gpu_us\":[", first ? 1 : 2,
                 pass, candidate);
          for (int i = 0; i < 48; ++i) {
            auto start = chrono::steady_clock::now();
            auto cb = [queueGPU commandBuffer];
            auto enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:p];
            [enc setBuffer:x offset:0 atIndex:0];
            [enc setBuffer:w offset:0 atIndex:1];
            [enc setBuffer:y offset:0 atIndex:2];
            [enc setBuffer:gs offset:0 atIndex:3];
            unsigned k = first ? 768 : 4096;
            if (!compact)
              [enc setBytes:&k length:4 atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(first ? 128 : 12, gs.length / (2 * sizeof(nano_grouped::Group)), 1)
                threadsPerThreadgroup:MTLSizeMake(first ? 32 : 64, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            auto end = chrono::steady_clock::now();
            if (cb.error || cb.GPUEndTime <= cb.GPUStartTime)
              abort();
            printf("%s[%.3f,%.3f]", i ? "," : "", chrono::duration<double, micro>(end - start).count(),
                   1e6 * (cb.GPUEndTime - cb.GPUStartTime));
          }
          auto values = result(y, first, compact);
          if (reference.empty())
            reference = values;
          if (reference != values)
            abort();
          puts("]}");
          fflush(stdout);
        }
      }
    }
  }
}
