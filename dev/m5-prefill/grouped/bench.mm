#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "metal/kernels/common/nano_layout.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <numeric>
#include <random>
#include <vector>

using namespace nano_layout;
using Buffer = id<MTLBuffer>;
using Encoder = id<MTLComputeCommandEncoder>;
using Pipeline = id<MTLComputePipelineState>;
#ifdef WIDE_WINDOW
constexpr unsigned maxRows = 1024;
#else
constexpr unsigned maxRows = 128;
#endif
constexpr unsigned codes = 4096 * 768 / 2, bytes = codes + codes / 16;
static_assert(rows == 8 && routes == 10 && activation == 40960);

void check(bool ok, const char *why) {
  if (!ok) {
    fprintf(stderr, "%s\n", why);
    exit(1);
  }
}

struct GPU {
  id<MTLDevice> device = MTLCreateSystemDefaultDevice();
  id<MTLCommandQueue> queue = [device newCommandQueue];
  id<MTLLibrary> lib;
  GPU() {
    NSError *error = nil;
    lib = [device newLibraryWithURL:[NSURL fileURLWithPath:@"grouped.metallib"] error:&error];
    check(lib != nil, error.localizedDescription.UTF8String);
    fprintf(stderr, "%s\n", device.name.UTF8String);
  }
  Pipeline pipeline(NSString *name) {
    NSError *error = nil;
    id<MTLFunction> fn = [lib newFunctionWithName:name];
    check(fn != nil, name.UTF8String);
    auto p = [device newComputePipelineStateWithFunction:fn error:&error];
    check(p != nil, error.localizedDescription.UTF8String);
    check(p.threadExecutionWidth == 32, "unexpected SIMD width");
    return p;
  }
  Buffer buffer(size_t size) {
    auto b = [device newBufferWithLength:size options:MTLResourceStorageModeShared];
    check(b != nil, "allocation failed");
    memset(b.contents, 0, size);
    return b;
  }
  template<class F> double run(F encode, unsigned iterations = 1) {
    @autoreleasepool {
      auto cb = [queue commandBuffer];
      auto e = [cb computeCommandEncoder];
      for (unsigned i = 0; i < iterations; ++i) encode(e);
      [e endEncoding];
      [cb commit];
      [cb waitUntilCompleted];
      check(cb.status == MTLCommandBufferStatusCompleted, cb.error.localizedDescription.UTF8String);
      return (cb.GPUEndTime - cb.GPUStartTime) * 1e6 / iterations;
    }
  }
};

void bind(Encoder e, Pipeline p, std::initializer_list<Buffer> args) {
  [e setComputePipelineState:p];
  unsigned i = 0;
  for (auto b : args) [e setBuffer:b offset:0 atIndex:i++];
}
void grid(Encoder e, unsigned x, unsigned y, unsigned z, unsigned threads = 256) {
  [e dispatchThreadgroups:MTLSizeMake(x,y,z) threadsPerThreadgroup:MTLSizeMake(threads,1,1)];
}
float widen(uint16_t x) { return std::bit_cast<float>(unsigned(x) << 16); }
float bf(float x) {
  unsigned u = std::bit_cast<unsigned>(x);
  return widen((u + 0x7fff + ((u >> 16) & 1)) >> 16);
}

constexpr const char *names[] = {"splash", "ordered8", "mpp16", "scalar16"};
constexpr unsigned variants = std::size(names);

struct Bench : GPU {
  Pipeline readNorm = pipeline(@"nano_read_norm"), gemm = pipeline(@"nano_gemm_bf16");
  Pipeline route = pipeline(@"nano_route"), latent = pipeline(@"nano_latent"), sum = pipeline(@"nano_sum");
  Pipeline act = pipeline(@"nano_activation"), pack = pipeline(@"regroup");
  Pipeline kernels[variants] = {pipeline(@"nano_bank_gemm"), pipeline(@"ordered8"), pipeline(@"mpp16"), pipeline(@"scalar16")};
  Buffer norm = buffer(3072 * 4), gate = buffer(512 * 3072 * 2), down = buffer(768 * 3072 * 2);
  Buffer bias = buffer(512 * 4), table = buffer(30001 * 8);
  Buffer w1 = buffer(512 * bytes), w2 = buffer(512 * bytes);
  Buffer residuals = buffer(maxRows * streams * 4), dense = buffer(rows * activation * 2);
  Buffer projected = buffer(rows * projection * 4);
  Buffer ids = buffer(maxRows * routes * 8), factors = buffer(maxRows * routes * 4);
  Buffer x = buffer(maxRows * activation * 2), hidden = buffer(maxRows * activation * 2);
  Buffer first = buffer(maxRows * activation * 4), second = buffer(maxRows * activation * 4);
  Buffer reduced = buffer(maxRows * scratch * 4);
  Buffer groups = buffer(maxRows * routes * 18 * 4), indirect = buffer(6 * 4);
  std::array<float,4> mix{};
  unsigned n = 0, expected[variants]{};
  std::ifstream traces{"streams", std::ios::binary};

  explicit Bench(const char *path) {
    std::ifstream shard(path, std::ios::binary), offsets("offsets");
    auto load = [&](void *dst, unsigned size) {
      size_t offset;
      check(bool(offsets >> offset), "bad manifest");
      check(bool(shard.seekg(offset).read((char *)dst, size)), "bad shard");
    };
    uint16_t values[3072];
    load(values, 6);
    for (unsigned i = 0; i < 3; ++i) mix[i] = bf(1.f / (1.f + std::exp(-widen(values[i]))));
    load(values, sizeof(values));
    std::transform(values, values + 3072, (float *)norm.contents, widen);
    for (Buffer b : {gate, down, bias}) load(b.contents, b.length);
    for (Buffer b : {w1, w2}) {
      auto dst = (uint8_t *)b.contents;
      for (unsigned j = 0; j < 512; ++j, dst += bytes) {
        load(dst, codes);
        load(dst + codes, codes / 16);
      }
    }
    auto t = (float *)table.contents;
    for (int i = -15000; i <= 15000; ++i) {
      double v = std::exp2(i / 128.);
      *t++ = float(v);
      *t++ = float(v - float(v));
    }
  }

  // Set up real per-row inputs outside timing. Only the controlled cases
  // override the expert IDs, rotating their slots independently on each row.
  void prepare(unsigned prompt, unsigned count, unsigned distinct = 0) {
    n = count;
    check(bool(traces.seekg(prompt * residuals.length).read((char *)residuals.contents, residuals.length)), "bad trace");
    if (distinct) {
      std::mt19937 rng(42);
      std::array<unsigned,512> pool;
      std::iota(pool.begin(), pool.end(), 0);
      std::shuffle(pool.begin(), pool.end(), rng);
      for (unsigned r = 0; r < n; ++r)
        for (unsigned s = 0; s < routes; ++s)
          ((unsigned *)ids.contents)[(r + (r / rows) * rows) * routes + (r * 3 + s) % routes] = pool[(r * routes + s) % distinct];
    }
    run([&](Encoder e) {
      const unsigned width = 3072;
      for (unsigned r = 0; r < n; r += rows) {
        unsigned live = std::min(n - r, unsigned(rows));
        bind(e, readNorm, {residuals, norm, dense});
        [e setBufferOffset:r * streams * 4 atIndex:0];
        [e setBytes:mix.data() length:16 atIndex:3];
        grid(e, 1, 1, live);
        for (bool isGate : {true,false}) {
          bind(e, gemm, {dense, isGate ? gate : down, projected});
          [e setBufferOffset:isGate ? 0 : 512 * 4 atIndex:2];
          [e setBytes:&width length:4 atIndex:3];
          grid(e, isGate ? 64 : 96, 1, 1);
        }
        if (!distinct) {
          bind(e, route, {projected, bias, ids, factors, table});
          [e setBufferOffset:r * routes * 8 atIndex:2];
          [e setBufferOffset:r * routes * 4 atIndex:3];
          grid(e, 1, 1, live, 32);
        }
        bind(e, latent, {projected, x, ids});
        [e setBufferOffset:512 * 4 atIndex:0];
        [e setBufferOffset:r * activation * 2 atIndex:1];
        [e setBufferOffset:r * routes * 8 atIndex:2];
        grid(e, 3, 1, live);
      }
    });
    if (distinct) std::fill_n((float *)factors.contents, n * routes, 3.16f / float(routes));
  }

  unsigned idAt(unsigned i) const { return ((unsigned *)ids.contents)[i + (i / 80) * 80]; }

  void describe(const char *label) {
    unsigned local = 0;
    std::array<unsigned,512> counts{};
    for (unsigned r = 0; r < n; r += rows) {
      std::array<bool,512> seen{};
      for (unsigned i = r * routes; i < std::min(n,r + rows) * routes; ++i) {
        unsigned id = idAt(i);
        check(id < 512, "bad ID");
        ++counts[id];
        if (!seen[id]) ++local;
        seen[id] = true;
      }
    }
    unsigned unique = 0, tiles8 = 0, tiles16 = 0;
    for (auto v : counts) {
      unique += v > 0;
      tiles8 += (v + 7) / 8;
      tiles16 += (v + 15) / 16;
    }
    fprintf(stderr, "%s %u rows: %u local, %u global\n", label, n, local, unique);
    printf("{\"case\":\"%s\",\"rows\":%u,\"unique\":%u,\"local\":%u,\"tiles8\":%u,\"tiles16\":%u",
           label,n,unique,local,tiles8,tiles16);
    expected[1] = tiles8;
    expected[2] = expected[3] = tiles16;
  }

  void regroup(Encoder e, unsigned variant) {
    unsigned params[] = {n, variant == 1 ? 8u : 16u, 128, variant == 1 ? 96u : 48u};
    bind(e, pack, {ids, groups, indirect});
    [e setBytes:params length:16 atIndex:3];
    grid(e, 1, 1, 1, 512);
  }

  void project(Encoder e, unsigned variant, bool firstPass, unsigned r = 0) {
    const unsigned k = firstPass ? 768 : 4096;
    bind(e, kernels[variant], {firstPass ? x : hidden, firstPass ? w1 : w2,
                                firstPass ? first : second, variant ? groups : ids});
    [e setBytes:&k length:4 atIndex:4];
    if (variant) {
      unsigned threads = variant == 1 ? (firstPass ? 128 : 256) : (firstPass ? 64 : 128);
      [e dispatchThreadgroupsWithIndirectBuffer:indirect indirectBufferOffset:firstPass ? 0 : 12
                        threadsPerThreadgroup:MTLSizeMake(threads,1,1)];
    } else {
      [e setBufferOffset:r * activation * 2 atIndex:0];
      [e setBufferOffset:r * activation * 4 atIndex:2];
      [e setBufferOffset:r * routes * 8 atIndex:3];
      grid(e, firstPass ? 128 : 96, routes, std::min(n - r, unsigned(rows)), firstPass ? 128 : 256);
    }
  }
  void activate(Encoder e, unsigned r, unsigned live) {
    const unsigned expert = 1;
    bind(e, act, {first, hidden});
    [e setBufferOffset:r * activation * 4 atIndex:0];
    [e setBufferOffset:r * activation * 2 atIndex:1];
    [e setBytes:&expert length:4 atIndex:2];
    grid(e, activation / 32, 1, live, 32);
  }

  enum Stage { W1, W2, Chain };
  void dispatch(Encoder e, unsigned v, Stage stage) {
    if (v && stage == Chain) regroup(e,v);
    for (unsigned r = 0; r < n; r += v ? n : rows) {
      if (stage != W2) project(e,v,true,r);
      if (stage == Chain) activate(e, r, v ? n : std::min(n - r, unsigned(rows)));
      if (stage != W1) project(e,v,false,r);
    }
  }

  std::vector<float> snapshot(Buffer b, unsigned stride, unsigned width) {
    std::vector<float> result(n * width);
    for (unsigned r = 0; r < n; ++r)
      std::copy_n((float *)b.contents + r * stride, width, result.data() + r * width);
    return result;
  }

  void compare(const char *label, const std::vector<float> &ref, const std::vector<float> &actual, bool exact) {
    double norm2 = 0, error2 = 0, peak = 0;
    unsigned different = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
      double a = ref[i], d = a - actual[i];
      check(std::isfinite(d), "non-finite output");
      norm2 += a * a;
      error2 += d * d;
      peak = std::max(peak, std::abs(d));
      different += std::bit_cast<unsigned>(ref[i]) != std::bit_cast<unsigned>(actual[i]);
    }
    const double rel = std::sqrt(error2 / norm2);
    printf(",\"%s\":{\"count\":%zu,\"different\":%u,\"max_abs\":%.9g,\"rel_l2\":%.9g}",
           label,ref.size(),different,peak,rel);
    if ((exact && different) || !(rel < 0.02)) {
      fprintf(stderr,"%s: %u different, rel %.9g, max %.9g\n", label, different, rel, peak);
      exit(1);
    }
  }

  // Independently decode sampled dots in FP64 for every live token/slot.
  void spotCheck(bool firstPass) {
    constexpr int levels[] = {0,1,2,3,4,6,8,12,0,-1,-2,-3,-4,-6,-8,-12};
    unsigned k = firstPass ? 768 : 4096, cols = firstPass ? 4096 : 768;
    auto input = (uint16_t *)(firstPass ? x : hidden).contents;
    auto bank = (uint8_t *)(firstPass ? w1 : w2).contents;
    auto output = (float *)(firstPass ? first : second).contents;
    double peak = 0, maxScaled = 0;
    for (unsigned i = 0; i < n * routes; ++i) {
      unsigned col = (i * 197 + 31) % cols;
      auto a = input + (i / routes) * activation + (firstPass ? 0 : (i % routes) * k);
      auto w = bank + idAt(i) * bytes;
      double dot = 0, bound = 0;
      for (unsigned j = 0; j < k; ++j) {
        unsigned idx = col * k + j;
        auto code = (w[idx / 2] >> ((idx % 2) * 4)) & 15;
        double term = std::ldexp(double(widen(a[j])) * levels[code], int(w[codes + idx / 32]) - 128);
        dot += term;
        bound += std::abs(term);
      }
      double err = std::abs(dot - output[(i / routes) * activation + (i % routes) * cols + col]);
      check(err <= 1e-5 * bound, "FP64 spot check failed");
      peak = std::max(peak, err);
      if (bound > 0) maxScaled = std::max(maxScaled, err / bound);
    }
    printf(",\"cpu_w%u\":{\"dots\":%u,\"max_abs\":%.9g,\"max_scaled\":%.9g}",
           firstPass ? 1 : 2,n * routes,peak,maxScaled);
  }

  void validate() {
    std::vector<float> ref1, ref2, refSum;
    std::vector<uint16_t> refHidden(n * activation);
    for (unsigned v = 0; v < variants; ++v) {
      printf(",\"%s\":{\"variant\":%u", names[v], v);
      if (v) {
        memcpy(hidden.contents, refHidden.data(), refHidden.size() * 2);
        memset(second.contents, 255, n * activation * 4);
        run([&](Encoder e) { regroup(e,v); dispatch(e,v,W2); });
        compare("w2_same_input",ref2,snapshot(second,activation,7680),v == 1);
      }
      memset(first.contents, 255, n * activation * 4);
      memset(second.contents, 255, n * activation * 4);
      run([&](Encoder e) {
        dispatch(e,v,Chain);
        bind(e,sum,{second,factors,reduced});
        grid(e,3,1,n);
      });
      auto a = snapshot(first,activation,activation), b = snapshot(second,activation,7680);
      auto c = snapshot(reduced,scratch,768);
      if (!v) {
        spotCheck(true);
        spotCheck(false);
        ref1 = a;
        ref2 = b;
        refSum = c;
        memcpy(refHidden.data(), hidden.contents, refHidden.size() * 2);
      } else {
        check(((unsigned *)indirect.contents)[1] == expected[v], "unexpected group count");
        compare("w1",ref1,a,v == 1);
        compare("w2_chain",ref2,b,v == 1);
        compare("sum",refSum,c,v == 1);
      }
      printf("}");
    }
    memcpy(hidden.contents, refHidden.data(), refHidden.size() * 2);
  }

  void measure(unsigned samples) {
    // Rotate command order. Standalone W1/W2 use a ready schedule, Chain
    // rebuilds the alternative schedule every iteration on the GPU.
    for (Stage stage : {W1,W2,Chain}) {
      std::vector<double> times[variants];
      for (unsigned i = 0; i <= samples; ++i) {
        for (unsigned j = 0; j < variants; ++j) {
          unsigned v = (i+j) % variants;
          if (v && stage != Chain) run([&](Encoder e) { regroup(e,v); });
          auto t = run([&](Encoder e) { dispatch(e,v,stage); }, n <= 8 ? 6 : n <= 32 ? 2 : 1);
          if (i) times[v].push_back(t);
        }
      }
      printf(",\"%s_us\":{", stage == W1 ? "w1" : stage == W2 ? "w2" : "chain");
      for (unsigned v = 0; v < variants; ++v) {
        printf("%s\"%s\":[",v ? "," : "",names[v]);
        for (unsigned i = 0; i < samples; ++i) printf("%s%.3f", i ? "," : "",times[v][i]);
        printf("]");
      }
      printf("}");
    }
    printf("}\n");
    fflush(stdout);
  }
};

int main(int argc, char **argv) {
  @autoreleasepool {
    check(argc == 3, "expected shard and sample count");
    Bench b(argv[1]);
    auto test = [&](const char *name, unsigned prompt, unsigned n, unsigned distinct = 0) {
      b.prepare(prompt,n,distinct);
      b.describe(name);
      b.validate();
      b.measure(atoi(argv[2]));
    };
#ifdef WIDE_WINDOW
    for (unsigned n : {8, 128, 256, 512, 1024})
      test("code", 0, n);
#else
    test("shared",0,8,10);
    test("pairs",0,8,40);
    test("disjoint",0,8,80);
    test("shared",0,128,10);
    for (unsigned prompt : {0,1})
      for (unsigned n : {6,8,32,128})
        test(prompt ? "random" : "repeat",prompt,n);
#endif
  }
}
