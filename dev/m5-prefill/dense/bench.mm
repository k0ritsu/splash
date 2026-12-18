#include "input.h"

struct Case {
  string path, kind, a, b, out;
  int tm, tn, tk, sg, relax;
  id<MTLComputePipelineState> pipe;
  id<MTLComputePipelineState> converter;
  bool stream() const { return kind == "stream"; }

  void measure(int m, int n, int k, double seconds = 0) {
    @autoreleasepool {
      const int bytes = stream() ? m << 20 : 0; // stream case uses m in MiB
      const int threads = bytes / 512;
      Input x(a, stream() ? 32 : m * k, 17), w(b, stream() ? 32 : n * k, 10101);
      Buffer src = stream() ? alloc(bytes) : x.data;
      Buffer dst = alloc(stream() ? threads * 16 : m * n * 4);
      if (stream())
        for (int i = 0; i < bytes / 4; ++i)
          ((unsigned *)src.contents)[i] = hash32(i);
      memset(dst.contents, 0xff, dst.length);
      int dims[4] = {m, n, k, 0};
      bool expand = kind == "expand_x";
      Buffer scratch = converter ? alloc(expand ? m * k * 2 : n * k) : nil;
      auto run = [&](int repeats, bool prepare = false) {
        @autoreleasepool {
          auto cb = [queueGPU commandBuffer];
          auto enc = [cb computeCommandEncoder];
          auto grid = stream() ? MTLSizeMake(threads / 256, 1, 1) : MTLSizeMake(n / tn, m / tm, 1);
          for (int i = 0; i < repeats; ++i) {
            if (converter && (kind != "cached_w" || prepare)) {
              [enc setComputePipelineState:converter];
              [enc setBuffer:(expand ? x.data : w.data) offset:0 atIndex:0];
              if (expand)
                [enc setBuffer:x.scale offset:0 atIndex:1];
              [enc setBuffer:scratch offset:0 atIndex:(expand ? 2 : 1)];
              [enc dispatchThreads:MTLSizeMake(expand ? m * k : n * k / 2, 1, 1)
                  threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            if (i == 0 || converter) {
              [enc setComputePipelineState:pipe];
              [enc setBuffer:(expand ? scratch : src) offset:0 atIndex:0];
              [enc setBuffer:(stream() ? dst : converter && !expand ? scratch : w.data) offset:0 atIndex:1];
              if (!stream()) {
                [enc setBuffer:dst offset:0 atIndex:2];
                [enc setBytes:dims length:sizeof(dims) atIndex:3];
                [enc setBuffer:x.scale offset:0 atIndex:4];
                [enc setBuffer:w.scale offset:0 atIndex:5];
              }
            }
            [enc dispatchThreadgroups:grid threadsPerThreadgroup:MTLSizeMake(stream() ? 256 : sg * 32, 1, 1)];
          }
          [enc endEncoding];
          [cb commit];
          [cb waitUntilCompleted];
          if (cb.error || cb.GPUEndTime <= cb.GPUStartTime) {
            NSLog(@"GPU error %@", cb.error);
            abort();
          }
          return cb.GPUEndTime - cb.GPUStartTime;
        }
      };
      run(1, true);
      double warm = run(2) / 2;
      int repeats = clamp(int(.004 / warm), 1, 256);
      vector<double> samples;
      double total = 0;
      do {
        double dt = run(repeats);
        samples.push_back(dt / repeats);
        total += dt;
      } while (samples.size() < 9 || total < seconds);
      double err = 0, norm = 0;
      for (int i = 0; i < 97; ++i) {
        if (stream()) {
          int j = hash32(i) % (threads * 4);
          unsigned sum = 0;
          for (int l = 0; l < 32; ++l)
            sum += hash32(j + l * threads * 4);
          if (sum != ((unsigned *)dst.contents)[j])
            abort();
          continue;
        }
        int j = i == 0 ? 0 : i == 1 ? m * n - 1 : hash32(i) % (m * n);
        double ref = 0;
        for (int l = 0; l < k; ++l)
          ref += double(x.ref(j / n * k + l)) * w.ref(j % n * k + l);
        float got = out == "int"      ? ((int *)dst.contents)[j]
                    : out == "half"   ? float(((_Float16 *)dst.contents)[j])
                    : out == "bfloat" ? bit_cast<float>(uint32_t(((uint16_t *)dst.contents)[j]) << 16)
                                      : ((float *)dst.contents)[j];
        if (!isfinite(got))
          abort();
        err += pow(got - ref, 2);
        norm += ref * ref;
      }
      double rel = sqrt(err / max(1., norm));
      double work = stream() ? bytes * 1e-9 : 2e-12 * m * n * k;
      double first = samples.front(), last = samples.back();
      sort(samples.begin(), samples.end());
      double median = samples[samples.size() / 2];
      printf("%s,%s,%s,%s,%d,%d,%d,%d,%d,%d,%d,%d,%d,%zu,%.6f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.8g\n",
             kind.c_str(), a.c_str(), b.c_str(), out.c_str(), tm, tn, tk, sg, relax, m, n, k, repeats,
             samples.size(), total, median * 1e6, work / samples.front(), work / median,
             work * samples.size() * repeats / total, work / samples[samples.size() * 9 / 10], work / first,
             work / last, rel);
      fflush(stdout);
      if (rel > ((out == "half" || out == "bfloat") ? .06
                 : relax                            ? .01
                 : (a == "float" || b == "float")   ? 1e-4
                                                    : 0)) {
        fprintf(stderr, "Validation failed %s %s %.6g\n", a.c_str(), b.c_str(), rel);
        exit(2);
      }
    }
  }
};

int main(int argc, char **) {
  @autoreleasepool {
    gpu = MTLCreateSystemDefaultDevice();
    queueGPU = [gpu newCommandQueue];
    NSLog(@"%@ family10=%d", gpu.name, [gpu supportsFamily:MTLGPUFamilyApple10]);
    puts("kind,a,b,out,tm,tn,tk,sg,relax,m,n,k,repeats,samples,gpu_s,median_us,peak,median,sustained,p10,"
         "first,last,rel_l2");
    Case c;
    while (cin >> c.path >> c.kind >> c.a >> c.b >> c.out >> c.tm >> c.tn >> c.tk >> c.sg >> c.relax) {
      @autoreleasepool {
        NSError *err = nil;
        auto lib = [gpu newLibraryWithURL:[NSURL fileURLWithPath:@(c.path.c_str())] error:&err];
        auto fn = [lib newFunctionWithName:@"bench"];
        c.pipe = fn ? [gpu newComputePipelineStateWithFunction:fn error:&err] : nil;
        if (!c.pipe || c.pipe.threadExecutionWidth != 32 ||
            c.pipe.maxTotalThreadsPerThreadgroup < c.sg * 32) {
          NSLog(@"Pipeline failed %s %s %@", c.a.c_str(), c.b.c_str(), err);
          return 1;
        }
        if (c.kind == "expand_x" || c.kind == "widen_w" || c.kind == "cached_w") {
          auto conv = [gpu newLibraryWithURL:[NSURL fileURLWithPath:@"convert.metallib"] error:&err];
          auto fn2 = [conv newFunctionWithName:c.kind == "expand_x" ? @"expand_x" : @"widen_w"];
          c.converter = [gpu newComputePipelineStateWithFunction:fn2 error:&err];
          if (!c.converter)
            abort();
          if (c.tm == 64)
            c.measure(4096, 4096, 4096, 1);
          for (int m : {8, 32, 128, 512})
            if (m >= c.tm) {
              c.measure(m, 4096, 768, .1);
              c.measure(m, 768, 4096, .1);
              c.measure(m, 4096, 3072, .1);
            }
          continue;
        }
        if (argc > 1) {
          if (c.stream())
            c.measure(512, 0, 0, .4);
          else
            c.measure(4096, 4096, 4096, .45);
          continue;
        }
        if (c.stream()) {
          for (int size : {8, 32, 128, 512, 1024})
            c.measure(size, 0, 0, size == 1024 ? 2 : .25);
          continue;
        }
        bool base = c.tm == 64 && c.tn == 64 && (c.tk == 128 || c.kind == "simd");
        bool mainType = c.a == c.b && (c.a == "half" || c.a == "bfloat" || c.a == "int8_t" || c.a == "float");
        c.measure(2048, 2048, 2048, base && mainType ? .5 : 0);
        if (base) {
          c.measure(4096, 4096, 4096,
                    mainType && base && c.kind == "gemm" && c.out == "float" && !c.relax ? 10 : 1);
          c.measure(64, 4096, 3072);
          c.measure(512, 4096, 3072, mainType ? .5 : 0);
          c.measure(128, 4096, 768);
          c.measure(128, 768, 4096);
        }
        if (mainType && c.out != "half" && c.out != "bfloat") {
          for (int m : {8, 16, 32, 64, 128, 256, 512, 1024, 2048}) {
            if (m < c.tm || (base && (m == 64 || m == 512)))
              continue;
            c.measure(m, 4096, 3072);
          }
          if (c.a == "bfloat" && (base || c.tm <= 32)) {
            for (int m : {8, 32, 128, 512})
              if (m >= c.tm)
                for (int n : {512, 768, 3072, 4608, 9216, 12288})
                  c.measure(m, n, 3072);
          }
        }
      }
    }
  }
}
