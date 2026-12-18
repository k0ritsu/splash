#include "../../dense/input.h"
#include "metal/kernels/common/nano_grouped.h"
#include <sys/file.h>
#include <chrono>

static Buffer readData(const char *name, size_t bytes) {
  auto b = alloc(bytes);
  auto f = fopen(name, "rb");
  if (!f || fread(b.contents, 1, bytes, f) != bytes || fclose(f)) abort();
  return b;
}

int main(int argc, char **argv) {
  @autoreleasepool {
    int lock = open("/tmp/splash-m5-gpu.lock", O_RDWR | O_CREAT, 0600);
    if (argc != 2 || lock < 0 || flock(lock, LOCK_EX)) return 1;
    gpu = MTLCreateSystemDefaultDevice();
    queueGPU = [gpu newCommandQueue];
    auto pipeline = [&](NSString *path, NSString *name) {
      NSError *err = nil;
      auto lib = [gpu newLibraryWithURL:[NSURL fileURLWithPath:path] error:&err];
      auto p = [gpu newComputePipelineStateWithFunction:[lib newFunctionWithName:name] error:&err];
      if (!p || p.threadExecutionWidth != 32) { NSLog(@"%@", err); abort(); }
      return p;
    };
    auto refine = pipeline(@"inplace.metallib", @"refine");
    auto x = readData("x2.bin", 10240 * 4096 * 2), w = readData("bank.bin", 512 * 768 * 128 * 17);
    auto ids = readData("ids.bin", 10240 * 4), y = alloc(1024 * 40960 * 4);
    vector<vector<unsigned>> routes(512);
    for (unsigned r = 0; r < 10240; ++r) routes.at(((unsigned *)ids.contents)[r]).push_back(r);
    for (string variant : {"ordered", "fast", "adaptive"}) {
      bool ordered = variant == "ordered";
      auto p = pipeline(@(argv[1]), ordered ? @"nano_ordered8" : @"nano_mpp16");
      unsigned width = ordered ? 8 : 32, k = 4096, band = 126;
      vector<nano_grouped::Group> groups;
      for (unsigned i = 0; i < 512; ++i) {
        auto &v = routes[i];
        for (unsigned j = 0; j < v.size(); j += width) {
          for (unsigned t = 0; t < width; t += 16) {
            unsigned n = unsigned(min<size_t>(width - t, v.size() - j > t ? v.size() - j - t : 0));
            nano_grouped::Group g{i, n, {}};
            if (n) copy_n(&v[j + t], min(n, 16u), g.routes);
            groups.push_back(g);
          }
        }
      }
      auto gs = [gpu newBufferWithBytes:groups.data() length:groups.size() * sizeof(groups[0])
                                options:MTLResourceStorageModeShared];
      vector<double> wall, device;
      for (int i = 0; i < 17; ++i) {
        auto start = chrono::steady_clock::now();
        auto cb = [queueGPU commandBuffer];
        auto enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:p];
        auto bind = [&](Buffer b, int index) { [enc setBuffer:b offset:0 atIndex:index]; };
        bind(x, 0); bind(w, 1); bind(y, 2); bind(gs, 3);
        [enc setBytes:&k length:4 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(12, groups.size() / (ordered ? 1 : 2), 1)
            threadsPerThreadgroup:MTLSizeMake(ordered ? 256 : 64, 1, 1)];
        if (variant == "adaptive") {
          [enc setComputePipelineState:refine];
          bind(ids, 2); bind(y, 3);
          [enc setBytes:&band length:4 atIndex:5];
          [enc dispatchThreadgroups:MTLSizeMake(10240 * 768 / 128, 1, 1)
              threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        auto end = chrono::steady_clock::now();
        if (cb.error || cb.GPUEndTime <= cb.GPUStartTime) abort();
        if (i >= 2) {
          wall.push_back(chrono::duration<double, micro>(end - start).count());
          device.push_back(1e6 * (cb.GPUEndTime - cb.GPUStartTime));
        }
      }
      sort(wall.begin(), wall.end()); sort(device.begin(), device.end());
      printf("{\"mode\":\"%s\",\"median_us\":%.3f,\"gpu_us\":%.3f}\n", variant.c_str(), wall[7], device[7]);
      auto f = fopen((variant + ".bin").c_str(), "wb");
      for (int r = 0; r < 1024; ++r)
        if (!f || fwrite((float *)y.contents + r * 40960, 4, 7680, f) != 7680) abort();
      if (fclose(f)) abort();
    }
  }
}
