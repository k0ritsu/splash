// Build and run from this directory. The executable takes the library path and optional expert count.
// xcrun metal -std=metal4.1 -O3 bench.metal -o /tmp/integer.metallib
// clang++ -std=c++20 -O3 -fobjc-arc -framework Metal -framework Foundation bench.mm -o /tmp/integer
// /tmp/integer /tmp/integer.metallib 64
#include "../../dense/input.h"
#include <sys/file.h>

constexpr int N = 768, K = 4096;
using Pipe = id<MTLComputePipelineState>;

// Both weight formats encode identical signed values. Each X block reaches
// +/-127, making the ideal symmetric INT8 conversion exact for these inputs.
// Scales 1/2 and 1 keep even the worst dot product exact in FP32.
static int code(int i, bool x) {
  unsigned h = hash32(i + (x ? 123 : 456));
  if (!x) return int(h >> 28) - 8;
  if (i % 32 == 0) return h & 1 ? 127 : -127;
  return int(h % 255) - 127;
}

static float scale(int block, bool x) {
  return hash32(block + (x ? 42 : 999)) & 1 ? 1.f : .5f;
}

struct Data {
  Buffer bf, codes, scales, packed;
  Data(int count, bool x) : bf(alloc(2 * count)), codes(alloc(count)), scales(alloc(count / 8)),
                            packed(x ? nil : alloc(count / 2)) {
    auto q = (int8_t *)codes.contents;
    auto b = (uint16_t *)bf.contents;
    auto s = (float *)scales.contents;
    for (int j = 0; j < count / 32; ++j) {
      s[j] = scale(j, x);
      for (int i = 32 * j; i < 32 * j + 32; ++i) {
        q[i] = code(i, x);
        b[i] = bit_cast<uint32_t>(q[i] * s[j]) >> 16;
      }
    }
    if (!x)
      for (int i = 0; i < count; i += 2)
        ((uint8_t *)packed.contents)[i / 2] = (q[i] & 15) | ((q[i + 1] & 15) << 4);
  }
};

static void validate(Buffer out, int m, int experts, bool scaled, const string &name) {
  for (int t = 0; t < 257; ++t) {
    int p = t == 0 ? 0 : t == 1 ? experts * m * N - 1 : hash32(t) % (experts * m * N);
    int x = p / N * K, w = (p / (m * N) * N + p % N) * K;
    double ref = 0;
    for (int k = 0; k < K; k += 32) {
      int dot = 0;
      for (int l = k; l < k + 32; ++l) dot += code(x + l, true) * code(w + l, false);
      ref += scaled ? dot * scale((x + k) / 32, true) * scale((w + k) / 32, false) : dot;
    }
    float got = ((float *)out.contents)[p];
    if (got != ref) {
      fprintf(stderr, "%s validation failed at %d: %g vs %g\n", name.c_str(), p, got, ref);
      exit(2);
    }
  }
}

int main(int argc, char **argv) {
  @autoreleasepool {
    int experts = argc == 3 ? atoi(argv[2]) : 64;
    if (argc < 2 || argc > 3 || experts < 1 || experts > 128) {
      fprintf(stderr, "usage: bench path.metallib [experts 1..128]\n");
      return 1;
    }
    int lock = open("/tmp/splash-m5-gpu.lock", O_RDWR | O_CREAT, 0600);
    if (lock < 0 || flock(lock, LOCK_EX)) return 1;
    gpu = MTLCreateSystemDefaultDevice();
    queueGPU = [gpu newCommandQueue];
    NSError *err = nil;
    auto lib = [gpu newLibraryWithURL:[NSURL fileURLWithPath:@(argv[1])] error:&err];
    if (!lib) { NSLog(@"%@", err); return 1; }
    auto pipeline = [&](string name) -> Pipe {
      NSError *error = nil;
      auto fn = [lib newFunctionWithName:@(name.c_str())];
      auto p = fn ? [gpu newComputePipelineStateWithFunction:fn error:&error] : nil;
      if (!p || p.threadExecutionWidth != 32) {
        NSLog(@"pipeline %s failed %@", name.c_str(), error);
        exit(1);
      }
      return p;
    };
    NSLog(@"%@", gpu.name);
    Pipe quant = pipeline("quantize");
    Data w(experts * N * K, false), x(experts * 32 * K, true);
    auto y = alloc(experts * 32 * N * sizeof(float));
    auto q = alloc(x.codes.length), scales = alloc(x.scales.length);
    puts("kernel,convert,experts,m,n,k,repeats,samples,median_batch_us,median_expert_us,median_tops");
    for (int m : {16, 32}) {
      for (string name : {"bf16", "bf16_k32", "i8", "i4", "i8_k32", "i4_k32", "i8_scaled", "i4_scaled"}) {
        Pipe gemm = pipeline(name);
        bool bf = name.starts_with("bf16"), scaled = name.ends_with("scaled");
        for (bool convert : {false, true}) {
          if (convert && !scaled) continue;
          Buffer a = bf ? x.bf : convert ? q : x.codes;
          Buffer b = bf ? w.bf : name.starts_with("i4") ? w.packed : w.codes;
          Buffer sa = convert ? scales : x.scales;
          auto run = [&](int repeats) {
            @autoreleasepool {
              auto cb = [queueGPU commandBuffer];
              auto enc = [cb computeCommandEncoder];
              auto bind = [&](Buffer buf, int i) { [enc setBuffer:buf offset:0 atIndex:i]; };
              for (int r = 0; r < repeats; ++r) {
                if (convert) {
                  [enc setComputePipelineState:quant];
                  bind(x.bf, 0); bind(q, 1); bind(scales, 2);
                  [enc dispatchThreadgroups:MTLSizeMake(experts * m * K / 256, 1, 1)
                      threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                [enc setComputePipelineState:gemm];
                bind(a, 0); bind(b, 1); bind(y, 2); bind(sa, 3); bind(w.scales, 4);
                [enc dispatchThreadgroups:MTLSizeMake(N / 32, m / 16, experts)
                    threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
              }
              [enc endEncoding];
              [cb commit];
              [cb waitUntilCompleted];
              if (cb.error || cb.GPUEndTime <= cb.GPUStartTime) {
                NSLog(@"GPU error %@", cb.error);
                exit(1);
              }
              return cb.GPUEndTime - cb.GPUStartTime;
            }
          };
          memset(y.contents, 0xff, y.length);
          run(1);
          validate(y, m, experts, bf || scaled, name);
          int repeats = clamp(int(.004 / (run(2) / 2)), 1, 256);
          vector<double> samples;
          for (int i = 0; i < 15; ++i) samples.push_back(run(repeats) / repeats);
          sort(samples.begin(), samples.end());
          double us = samples[7] * 1e6;
          printf("%s,%d,%d,%d,%d,%d,%d,%zu,%.4f,%.4f,%.4f\n", name.c_str(), convert, experts,
                 m, N, K, repeats, samples.size(), us, us / experts, 2e-6 * experts * m * N * K / us);
          fflush(stdout);
        }
      }
    }
  }
}
