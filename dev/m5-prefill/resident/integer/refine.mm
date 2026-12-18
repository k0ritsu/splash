#include "../../dense/input.h"
#include <sys/file.h>

static Buffer readData(const char *name, size_t bytes) {
  auto b = alloc(bytes);
  auto f = fopen(name, "rb");
  if (!f || fread(b.contents, 1, bytes, f) != bytes || fclose(f)) abort();
  return b;
}

int main() {
  @autoreleasepool {
    int lock = open("/tmp/splash-m5-gpu.lock", O_RDWR | O_CREAT, 0600);
    if (lock < 0 || flock(lock, LOCK_EX)) return 1;
    gpu = MTLCreateSystemDefaultDevice();
    queueGPU = [gpu newCommandQueue];
    NSError *err = nil;
    auto lib = [gpu newLibraryWithURL:[NSURL fileURLWithPath:@"refine.metallib"] error:&err];
    auto pipe = [gpu newComputePipelineStateWithFunction:[lib newFunctionWithName:@"refine"] error:&err];
    if (!pipe || pipe.threadExecutionWidth != 32) { NSLog(@"%@", err); return 1; }
    constexpr unsigned count = 10240 * 768;
    Buffer buffers[] = {readData("x2.bin", 10240 * 4096 * 2), readData("bank.bin", 512 * 768 * 128 * 17),
                        readData("ids.bin", 10240 * 4), readData("y2.bin", 1024 * 40960 * 4), alloc(count * 4)};
    for (unsigned band : {0, 4, 16, 64, 126, 124}) {
      // Only selected cells are overwritten. Reset outside the timed dispatch.
      for (int row = 0; row < 1024; ++row)
        memcpy((float *)buffers[4].contents + row * 7680, (float *)buffers[3].contents + row * 40960, 7680 * 4);
      vector<double> samples;
      for (int i = 0; i < 17; ++i) {
        auto cb = [queueGPU commandBuffer];
        auto enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pipe];
        for (int j = 0; j < 5; ++j) [enc setBuffer:buffers[j] offset:0 atIndex:j];
        [enc setBytes:&band length:4 atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(count / 128, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.error || cb.GPUEndTime <= cb.GPUStartTime) abort();
        if (i >= 2) samples.push_back(1e6 * (cb.GPUEndTime - cb.GPUStartTime));
      }
      sort(samples.begin(), samples.end());
      printf("{\"band\":%u,\"median_us\":%.3f}\n", band, samples[7]);
      auto f = fopen(("out" + to_string(band) + ".bin").c_str(), "wb");
      if (!f || fwrite(buffers[4].contents, 4, count, f) != count || fclose(f)) abort();
    }
  }
}
