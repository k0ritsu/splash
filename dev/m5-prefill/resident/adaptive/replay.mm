#include "../../dense/input.h"
#include <sys/file.h>
#include <chrono>

static Buffer readData(const char *name, size_t bytes) {
  auto b = alloc(bytes);
  auto f = fopen(name, "rb");
  if (!f || fread(b.contents, 1, bytes, f) != bytes || fclose(f)) abort();
  return b;
}

// Run the production dispatch on frozen input, including the row strides.
int main(int argc, char **argv) {
  @autoreleasepool {
    int lock = open("/tmp/splash-m5-gpu.lock", O_RDWR | O_CREAT, 0600);
    if (argc != 6 || lock < 0 || flock(lock, LOCK_EX)) return 1;
    gpu = MTLCreateSystemDefaultDevice();
    queueGPU = [gpu newCommandQueue];
    unsigned rows = stoul(argv[2]), n = stoul(argv[3]), k = stoul(argv[4]);
    bool expert = string(argv[5]) == "bank";
    bool mix = string(argv[5]) == "sum";
    NSError *err = nil;
    auto lib = [gpu newLibraryWithURL:[NSURL fileURLWithPath:@(argv[1])] error:&err];
    auto fn = [lib newFunctionWithName:mix ? @"nano_adaptive_sum" : expert ? @"nano_adaptive_bank" : @"nano_adaptive_dense"];
    if (!fn) { NSLog(@"%@", err); abort(); }
    auto p = [gpu newComputePipelineStateWithFunction:fn error:&err];
    if (!p || p.threadExecutionWidth != 32 || n % 4) { NSLog(@"%@", err); abort(); }
    unsigned stride = mix ? 3072 : expert ? 40960 : 262144;
    auto x = readData("x.bin", rows * 40960 * (mix ? 4 : 2));
    auto w = readData("w.bin", mix ? rows * 10 * 4 : expert ? 512 * 768 * 128 * 17 : n * k * 2);
    auto ids = expert ? readData("ids.bin", rows * 10 * 4) : nil;
    auto y = alloc(rows * stride * 4);
    for (int i = 0; i < 7; ++i) {
      auto start = chrono::steady_clock::now();
      auto cb = [queueGPU commandBuffer];
      auto enc = [cb computeCommandEncoder];
      [enc setComputePipelineState:p];
      [enc setBuffer:x offset:0 atIndex:0];
      [enc setBuffer:w offset:0 atIndex:1];
      [enc setBuffer:y offset:0 atIndex:2];
      if (expert) [enc setBuffer:ids offset:0 atIndex:3];
      if (!mix) [enc setBytes:&k length:4 atIndex:expert ? 4 : 3];
      [enc dispatchThreadgroups:MTLSizeMake(mix ? 3 : n / 4, expert ? 10 : 1, rows)
          threadsPerThreadgroup:MTLSizeMake(mix ? 256 : 128, 1, 1)];
      [enc endEncoding];
      [cb commit];
      [cb waitUntilCompleted];
      auto end = chrono::steady_clock::now();
      if (cb.error || cb.GPUEndTime <= cb.GPUStartTime) abort();
      printf("{\"k\":%u,\"n\":%u,\"rows\":%u,\"trial\":%d,\"wall_us\":%.3f,\"gpu_us\":%.3f}\n",
             k, n, rows, i, chrono::duration<double, micro>(end - start).count(),
             1e6 * (cb.GPUEndTime - cb.GPUStartTime));
    }
    auto f = fopen("result.bin", "wb");
    unsigned count = n * (expert ? 10 : 1);
    for (unsigned r = 0; r < rows; ++r)
      if (!f || fwrite((float *)y.contents + r * stride, 4, count, f) != count) abort();
    if (fclose(f)) abort();
  }
}
