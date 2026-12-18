#include "input.h"
#include "metal/kernels/common/nano_layout.h"

using Pipeline = id<MTLComputePipelineState>;
Pipeline load(const char *file, NSString *name) {
  NSError *error = nil;
  auto lib = [gpu newLibraryWithURL:[NSURL fileURLWithPath:@(file)] error:&error];
  auto fn = [lib newFunctionWithName:name];
  auto p = fn ? [gpu newComputePipelineStateWithFunction:fn error:&error] : nil;
  if (!p || p.threadExecutionWidth != 32) {
    NSLog(@"%@ %@", name, error);
    abort();
  }
  return p;
}

void compare(int n, bool mx, Pipeline splash, Pipeline small, Pipeline large) {
  constexpr int k = 3072, rows = 128;
  int weightBytes = n * k * (mx ? 1 : 2), scales = mx ? n * k / 32 : 0;
  int stride = weightBytes + scales, copies = (384 << 20) / stride + 1;
  auto bank = alloc(copies * stride);
  Input w(mx ? "mxe4" : "bfloat", n * k, 10101), x("bfloat", rows * k, 17), h("half", rows * k, 17);
  for (int i = 0; i < copies; ++i) {
    auto p = (char *)bank.contents + i * stride;
    memcpy(p, w.data.contents, weightBytes);
    if (mx)
      memcpy(p + weightBytes, w.scale.contents, scales);
  }
  auto padded = alloc(nano_layout::activation * rows * 2);
  for (int i = 0; i < rows; ++i)
    memcpy((char *)padded.contents + i * nano_layout::activation * 2, (char *)x.data.contents + i * k * 2,
           k * 2);
  auto dst = alloc(nano_layout::projection * rows * 4);
  for (int m : {8, 32, 128})
    for (int slots : {1, copies})
      for (int impl : {0, 1, 2}) {
        if (impl == 2 && m < 32)
          continue;
        int tm = impl == 0 ? 8 : impl == 1 ? 8 : 32, tn = impl == 0 ? 8 : impl == 1 ? 32 : 64;
        memset(dst.contents, 0xff, dst.length);
        auto run = [&] {
          @autoreleasepool {
            auto cb = [queueGPU commandBuffer];
            auto e = [cb computeCommandEncoder];
            [e setComputePipelineState:impl == 0 ? splash : impl == 1 ? small : large];
            int dims[4] = {m, n, k, 0};
            if (impl) {
              [e setBuffer:(mx ? h.data : x.data) offset:0 atIndex:0];
              [e setBuffer:dst offset:0 atIndex:2];
              [e setBytes:dims length:sizeof(dims) atIndex:3];
              [e setBuffer:x.scale offset:0 atIndex:4];
            } else
              [e setBytes:&k length:sizeof(k) atIndex:3];
            // Same amount of work in hot and rotating samples.
            for (int j = 0; j < copies; ++j) {
              int offset = j % slots * stride;
              [e setBuffer:bank offset:offset atIndex:1];
              if (impl) {
                [e setBuffer:bank offset:offset + (mx ? weightBytes : 0) atIndex:5];
                [e dispatchThreadgroups:MTLSizeMake(n / tn, m / tm, 1)
                    threadsPerThreadgroup:MTLSizeMake(impl == 1 ? 32 : 64, 1, 1)];
              } else
                for (int r = 0; r < m; r += 8) {
                  [e setBuffer:padded offset:r * nano_layout::activation * 2 atIndex:0];
                  [e setBuffer:dst offset:r * nano_layout::projection * 4 atIndex:2];
                  [e dispatchThreadgroups:MTLSizeMake(n / 8, 1, 1)
                      threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
            }
            [e endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.error || cb.GPUEndTime <= cb.GPUStartTime) {
              NSLog(@"%@", cb.error);
              abort();
            }
            return (cb.GPUEndTime - cb.GPUStartTime) / copies;
          }
        };
        run();
        run();
        vector<double> times;
        for (int j = 0; j < 21; ++j)
          times.push_back(run());
        sort(times.begin(), times.end());
        for (int i = 0; i < 257; ++i) {
          int r = hash32(i) % m, col = hash32(i + 33) % n;
          float ref = 0;
          for (int l = 0; l < k; ++l)
            ref += x.ref(r * k + l) * w.ref(col * k + l);
          float got = ((float *)dst.contents)[r * (impl ? n : nano_layout::projection) + col];
          if (ref != got) {
            fprintf(stderr, "impl %d got %g expected %g\n", impl, got, ref);
            abort();
          }
        }
        printf("%s,%d,%d,%d,%d,%s,%d,%d,%.3f,%.3f,%.3f,%.3f,%.3f\n", mx ? "MXFP8" : "BF16", m, n, k, slots,
               impl ? "MPP" : "Splash", tm, tn, times[2] * 1e6, times[10] * 1e6, times[18] * 1e6,
               2e-12 * m * n * k / times[10], stride * 1e-9 / times[10]);
        fflush(stdout);
      }
}

int main() {
  @autoreleasepool {
    gpu = MTLCreateSystemDefaultDevice();
    queueGPU = [gpu newCommandQueue];
    puts("weights,m,n,k,slots,kernel,tm,tn,p10_us,median_us,p90_us,tflops,logical_weight_GBs");
    for (bool mx : {false, true}) {
      auto splash = load("splash.metallib", mx ? @"nano_gemm_mxfp8" : @"nano_gemm_bf16");
      auto small = load(mx ? "mx8.metallib" : "bf8.metallib", @"bench");
      auto large = load(mx ? "mx32.metallib" : "bf32.metallib", @"bench");
      for (int n : {mx ? 4096 : 3072, mx ? 12288 : 9216}) {
        @autoreleasepool {
          compare(n, mx, splash, small, large);
        }
      }
    }
  }
}
