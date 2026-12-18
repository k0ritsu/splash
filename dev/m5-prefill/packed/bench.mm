#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

using Buffer = id<MTLBuffer>;
using Pipeline = id<MTLComputePipelineState>;
using Encoder = id<MTLComputeCommandEncoder>;
struct Shape { unsigned m, n, k; };
enum Stage { unpackW, pre16, staged, fused, packX, unpackX, fromHalf, count };
constexpr const char *names[] = {"unpack_w", "pre16", "staged", "fused", "pack_x", "unpack_x", "pack_fused"};

static void require(bool ok, NSString *message) {
  if (!ok) {
    fprintf(stderr, "%s\n", message.UTF8String);
    exit(1);
  }
}

int main(int argc, char **argv) {
  @autoreleasepool {
    require(argc == 7, @"Usage: bench metallib format M N K samples < inputs");
    NSString *fmt = @(argv[2]);
    Shape s = {unsigned(atoi(argv[3])), unsigned(atoi(argv[4])), unsigned(atoi(argv[5]))};
    const auto [m, n, k] = s;
    const int samples = atoi(argv[6]);
    const bool mx = [fmt hasPrefix:@"mx"];
    const bool four = [@[@"i4", @"e2m1", @"mx4"] containsObject:fmt];
    const unsigned tiles = m == 8 ? 1 : 2;
    require(m && n && k && !(m % (8*tiles)) && !(n % (8*tiles)) && !(k % 64) && samples > 0,
            @"Unexpected dimensions");
    auto device = MTLCreateSystemDefaultDevice();
    require(device != nil, @"No Metal device");
    auto queue = [device newCommandQueue];
    NSError *err = nil;
    auto lib = [device newLibraryWithURL:[NSURL fileURLWithPath:@(argv[1])] error:&err];
    require(lib != nil, err.description);
    auto pipeline = [&](NSString *name) -> Pipeline {
      auto fn = [lib newFunctionWithName:name];
      require(fn != nil, name);
      NSError *error = nil;
      auto p = [device newComputePipelineStateWithFunction:fn error:&error];
      require(p && p.threadExecutionWidth == 32, error.description ?: name);
      return p;
    };
    Pipeline decodeW = pipeline([@"unpack_" stringByAppendingString:fmt]);
    Pipeline decodeX = pipeline(@"unpack_mx8"), encodeX = pipeline(@"pack_x");
    Pipeline baseline = pipeline([NSString stringWithFormat:@"gemm_f16_%u", tiles]);
    Pipeline packed = pipeline([NSString stringWithFormat:@"gemm_%@_%u", fmt, tiles]);
    auto buffer = [&](size_t bytes, bool read = false) -> Buffer {
      auto b = [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
      require(b && (!read || fread(b.contents, 1, bytes, stdin) == bytes), @"Missing buffer data");
      return b;
    };
    // stdin contains X, optional reference MX codes and X16, packed W, reference W16.
    Buffer input = buffer(2*m*k, true), x = mx ? buffer(m*k + m*k/32) : input;
    Buffer refCodes = mx ? buffer(x.length, true) : nil;
    Buffer refX = mx ? buffer(2*m*k, true) : input;
    Buffer w = buffer(n*k/(four ? 2 : 1) + (mx ? n*k/32 : 4*n), true);
    Buffer refW = buffer(2*n*k, true);
    require(getchar() == EOF, @"Trailing input");
    Buffer x16 = mx ? buffer(2*m*k) : input, w16 = buffer(2*n*k);
    Buffer result = buffer(4*m*n), reference = buffer(4*m*n);
    auto dispatch = [&](Encoder enc, Stage stage, Buffer out) {
      auto unpack = [&](Pipeline p, Buffer src, Buffer dst, unsigned rows) {
        const unsigned dims[] = {k, rows*k};
        [enc setComputePipelineState:p];
        [enc setBuffer:src offset:0 atIndex:0];
        [enc setBuffer:dst offset:0 atIndex:1];
        [enc setBytes:dims length:sizeof(dims) atIndex:2];
        [enc dispatchThreads:MTLSizeMake(k/8, rows, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      };
      if (stage == packX || stage == fromHalf || (stage == staged && mx)) {
        const unsigned elements = m*k;
        [enc setComputePipelineState:encodeX];
        [enc setBuffer:input offset:0 atIndex:0];
        [enc setBuffer:x offset:0 atIndex:1];
        [enc setBytes:&elements length:4 atIndex:2];
        [enc dispatchThreads:MTLSizeMake(elements, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      }
      if (stage == unpackX || (stage == staged && mx)) unpack(decodeX, x, x16, m);
      if (stage == unpackW || stage == staged) unpack(decodeW, w, w16, n);
      if (stage == unpackW || stage == packX || stage == unpackX) return;
      const bool direct = stage == fused || stage == fromHalf;
      [enc setComputePipelineState:direct ? packed : baseline];
      [enc setBuffer:direct ? x : x16 offset:0 atIndex:0];
      [enc setBuffer:direct ? w : w16 offset:0 atIndex:1];
      [enc setBuffer:out offset:0 atIndex:2];
      [enc setBytes:&s length:sizeof(s) atIndex:3];
      [enc dispatchThreadgroups:MTLSizeMake(n/(8*tiles), m/(8*tiles), 1)
          threadsPerThreadgroup:MTLSizeMake(tiles == 1 ? 256 : 32, 1, 1)];
    };
    auto measure = [&](Stage stage, int repeats, Buffer out) -> double {
      @autoreleasepool {
        auto cb = [queue commandBuffer];
        Encoder enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeSerial];
        for (int i = 0; i < repeats; ++i) dispatch(enc, stage, out);
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        require(cb.status == MTLCommandBufferStatusCompleted, cb.error.description);
        return (cb.GPUEndTime - cb.GPUStartTime) * 1e6 / repeats;
      }
    };
    auto checkHalf = [](Buffer gpu, Buffer cpu, NSString *name) {
      auto a = static_cast<const _Float16 *>(gpu.contents), b = static_cast<const _Float16 *>(cpu.contents);
      for (size_t i = 0; i < gpu.length / 2; ++i)
        if (a[i] != b[i] || !std::isfinite(float(a[i])))
          require(false, [NSString stringWithFormat:@"%@[%zu] GPU %.10g CPU %.10g", name, i, float(a[i]), float(b[i])]);
    };

    measure(staged, 1, reference);
    if (mx) {
      require(!memcmp(x.contents, refCodes.contents, x.length), @"MXFP8 activation bytes differ");
      checkHalf(x16, refX, @"X");
    }
    checkHalf(w16, refW, @"W");
    auto y = static_cast<const float *>(reference.contents);
    for (Stage stage : {pre16, fused, fromHalf}) {
      if (!mx && stage == fromHalf) continue;
      memset(result.contents, 0xff, result.length);
      measure(stage, 1, result);
      require(!memcmp(reference.contents, result.contents, result.length), @"GEMM results differ");
    }
    // Independent FP64 dot products for 32 evenly spread columns in every row.
    auto a = static_cast<const _Float16 *>(refX.contents), b = static_cast<const _Float16 *>(refW.contents);
    double maxErr = 0, maxBoundRatio = 0;
    for (unsigned i = 0; i < m*n; ++i) require(std::isfinite(y[i]), @"Non-finite GEMM");
    for (unsigned r = 0; r < m; ++r) {
      for (unsigned j = 0; j < 32; ++j) {
        const unsigned col = j*(n-1)/31;
        double dot = 0, norm = 0;
        for (unsigned d = 0; d < k; ++d) {
          const double term = double(a[r*k+d])*double(b[col*k+d]);
          dot += term;
          norm += fabs(term);
        }
        double error = fabs(y[r*n+col] - dot);
        maxErr = std::max(maxErr, error);
        maxBoundRatio = std::max(maxBoundRatio, error / std::max(norm, 1e-30));
      }
    }
    require(maxBoundRatio < 1e-5, @"FP64 check failed");

    // A cold GPU can change frequency several-fold during the first samples.
    double warmUs = 0, cost = measure(pre16, 2, result);
    while (warmUs < 80000) {
      int reps = std::clamp(int(4000 / std::max(1., cost)), 1, 256);
      cost = measure(pre16, reps, result);
      require(cost > 0, @"Invalid warm-up GPU time");
      warmUs += cost * reps;
    }
    const int stages = mx ? count : packX;
    std::vector<Stage> order;
    int repeats[count] = {};
    NSMutableDictionary *times = [NSMutableDictionary dictionary];
    NSMutableDictionary *loops = [NSMutableDictionary dictionary];
    for (int i = 0; i < stages; ++i) {
      auto stage = Stage(i);
      order.push_back(stage);
      measure(stage, 2, result);
      double pilot = measure(stage, 4, result);
      repeats[i] = std::clamp(int(2500.0 / std::max(1., pilot)), 2, 256);
      times[@(names[i])] = [NSMutableArray array];
      loops[@(names[i])] = @(repeats[i]);
    }
    std::mt19937 rng(42);
    for (int i = 0; i < samples; ++i) {
      std::shuffle(order.begin(), order.end(), rng);
      for (Stage stage : order) {
        double us = measure(stage, repeats[stage], result);
        require(us > 0, @"Invalid GPU time");
        [times[@(names[stage])] addObject:@(us)];
      }
    }
    NSDictionary *report = @{@"device":device.name, @"format":fmt, @"m":@(m), @"n":@(n), @"k":@(k),
      @"warmup_us":@(warmUs), @"w_bytes":@(w.length), @"gpu_us":times, @"repeats":loops, @"fp64_max_abs":@(maxErr),
      @"fp64_max_normalized":@(maxBoundRatio), @"fp64_dots":@(32*m), @"exact_outputs":@(m*n),
      @"exact_weights":@(n*k), @"exact_mx_input_bytes":@(refCodes.length)};
    NSData *data = [NSJSONSerialization dataWithJSONObject:report options:0 error:&err];
    require(data != nil, err.description);
    fwrite(data.bytes, 1, data.length, stdout);
  }
}
