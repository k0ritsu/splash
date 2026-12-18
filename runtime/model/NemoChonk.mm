#include "TextGeneration.hpp"

#include "AwakeClock.hpp"
#include "metal/kernels/common/nano_grouped.h"
#include "model/Bfloat16.hpp"
#include "model/SafetensorsCheckpoint.hpp"
#include "model/SsdReaders.hpp"
#include "model/WeightImages.hpp"
#include "ops/NanoActivation.hpp"
#include "ops/NanoGemv.hpp"
#include "ops/NanoResident.hpp"

#import <Foundation/Foundation.h>

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <initializer_list>
#include <limits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <unordered_map>

namespace splash::model {
namespace {

namespace layout = nano_layout;
using Row = std::vector<float>;
using View = std::span<const float>;
constexpr int width = 3072, vocab = 262144, topK = 2048;
constexpr std::string_view pattern = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";

static_assert(layout::trace == pattern.size() * 3 * width && layout::projection == vocab);
static_assert(layout::scores == 16 * topK);

void checkConfig(const std::filesystem::path &directory) {
  NSData *data = [NSData dataWithContentsOfFile:@((directory / "params.json").c_str())];
  NSDictionary *p = data ? [NSJSONSerialization JSONObjectWithData:data options:0 error:nil] : nil;
  const auto matches = [](id object, NSDictionary *expected) {
    if (![object isKindOfClass:NSDictionary.class]) return false;
    for (NSString *key in expected)
      if (![object[key] isEqual:expected[key]]) return false;
    return true;
  };
  if (!matches(p, @{@"dim": @(width), @"max_position_embeddings": @(nanoContext), @"vocab_size": @(vocab), @"hybrid_layer_pattern": @(pattern.data()),
                    @"nope": @"nope", @"norm_eps": @(1e-5), @"n_heads": @16, @"n_kv_heads": @1, @"head_dim": @256,
                    @"ffn_type": @"squared_relu", @"squared_relu_tanh_clamp_scale": @16}) ||
      !matches(p[@"quantization"], @{@"quantize_indexer_q_projection": @YES}) ||
      !matches(p[@"dsa"], @{@"topk": @(topK), @"fp8_kv_cache": @YES, @"fp8_indexer": @YES,
                            @"head_dim": @128, @"n_heads": @4, @"rope_head_dim": @0, @"match_nope": @YES,
                            @"norm_eps": @(1e-6), @"ssmax_scaling": @NO}) ||
      !matches(p[@"moe"], @{@"num_experts": @512, @"num_experts_per_tok": @10, @"routed_scale": @3.16,
                            @"expert_latent_dim": @768, @"expert_latent_rms_norm": @YES, @"shortcut_moe_pos1": @YES,
                            @"use_load_balancing_bias": @YES, @"router_bias_space": @"score",
                            @"renorm_strategy": @"NORMALIZED_SIGMOID"}) ||
      !matches(p[@"gdp"], @{@"n_qk_heads": @24, @"n_v_heads": @24, @"qk_head_dim": @128, @"v_head_dim": @64,
                            @"conv_kernel_size": @4, @"output_gate": @"mamba2", @"num_householder": @3}) ||
      !matches(p[@"gdp"][@"decay"], @{@"activation": @"softplus", @"lower_bound": NSNull.null}) ||
      ![p[@"residual"] isKindOfClass:NSDictionary.class] ||
      !matches(p[@"residual"][@"wide_residual"], @{@"num_residuals": @3, @"wide_embedding": @NO}) ||
      !matches(p[@"residual"][@"wide_residual"][@"retention"], @{@"max_forget": @0.1}))
    throw std::invalid_argument("expected the NemoChonk Nano Preview params.json");
}

float bf(float x) { return widenBfloat16(roundBfloat16(x)); }
float sigmoid(float x) { return 1.f / (1.f + std::exp(-x)); }

// E4M3FN has three fraction bits, with spacing 2^-9 below the first normal.
// Scales are powers of two, so the round trip is exact in BF16.
float e4m3(float x, float scale) {
  const float a = std::min(std::abs(x) / scale, 448.f);
  // Extract the unbiased spacing directly. The clamped exponent lies in
  // [-6, 8], so shifting it down by three always yields a normal FP32.
  const auto exponent = std::bit_cast<uint32_t>(std::max(a, 0x1p-6f)) & 0x7f800000u;
  const float step = std::bit_cast<float>(exponent - (3u << 23));
  return std::copysign(std::nearbyint(a / step) * step * scale, x);
}

void quantize(std::span<float> x, size_t block = 32) {
  for (size_t i = 0; i < x.size(); i += block) {
    auto values = x.subspan(i, block);
    float peak = 0;
    for (float v : values) peak = std::max(peak, std::abs(v));
    if (!peak) continue;
    const float scale = std::exp2(std::ceil(std::log2(peak / 448.f)));
    for (float &v : values) v = e4m3(v, scale);
  }
}

float dot(View a, View b) { return std::inner_product(a.begin(), a.end(), b.begin(), 0.f); }

void norm(std::span<float> x, View weight) {
  const float inv = 1.f / std::sqrt(dot(x, x) / x.size() + 1e-5f);
  for (size_t i = 0; i < x.size(); ++i) x[i] = bf(x[i] * inv * weight[i]);
}

struct State {
  Row q, k, v, recurrent;
  std::vector<Row> keys, values;
};

// Per-token wall times in ms. GPU times are contained in submit, not additive.
struct Profile {
  bool enabled = std::getenv("SPLASH_NANO_PROFILE") != nullptr;
  double start = 0, load = 0, submit = 0, gpu = 0, expertGpu = 0, headGpu = 0;
  double quant = 0, gdp = 0, attention = 0;
  uint64_t loaded = 0;
  unsigned commands = 0, dispatches = 0;

  double now() const { return enabled ? awakeMilliseconds() : 0; }

  void report(unsigned rows = 1) const {
    if (enabled)
      std::fprintf(stderr, "nano wall=%.3f load=%.3f MiB=%.2f submit=%.3f gpu=%.3f expert_gpu=%.3f head_gpu=%.3f "
                           "quant=%.3f gdp=%.3f attention=%.3f commands=%u dispatches=%u rows=%u\n",
                   now() - start, load, loaded / 1048576., submit, gpu, expertGpu, headGpu, quant, gdp, attention,
                   commands, dispatches, rows);
  }
};

// Experts stay packed in both streaming and resident mode.
class Nano {
  Profile profile;
  metal::MetalBackend gpu;
  SafetensorsCheckpoint checkpoint;
  metal::MetalBuffer input, output;
  std::unordered_map<std::string, metal::MetalBuffer> matrices;
  std::unordered_map<std::string, Row> vectors;
  std::array<State, pattern.size()> states;

  const SourceTensor &tensor(const std::string &name, std::string_view type, std::vector<uint64_t> shape) {
    const auto &t = checkpoint.require(name);
    if (t.dtype != type || t.shape != shape) throw std::invalid_argument("unexpected tensor: " + name);
    return t;
  }

  const Row &weights(const std::string &name, uint32_t n, uint32_t taps = 1) {
    if (auto it = vectors.find(name); it != vectors.end()) return it->second;
    Row values(n * taps);
    std::vector<uint64_t> shape{n};
    if (taps > 1) shape.push_back(taps);
    if (name.ends_with("router_biases")) {
      tensor(name, "F32", shape).read(0, {reinterpret_cast<uint8_t *>(values.data()), n * sizeof(float)});
    } else {
      std::vector<uint16_t> bits(values.size());
      tensor(name, "BF16", shape).read(0, {reinterpret_cast<uint8_t *>(bits.data()), bits.size() * 2});
      std::ranges::transform(bits, values.begin(), widenBfloat16);
    }
    return vectors.emplace(name, std::move(values)).first->second;
  }

  static constexpr size_t expertBytes = 4096 * 768 / 32 * 17;
  metal::MetalBuffer embeddings;
  std::unordered_map<std::string, metal::MetalBuffer> banks;

  void readExpert(const std::string &name, uint32_t n, uint32_t k, uint8_t *bytes) {
    const size_t codes = size_t{n} * k / 2;
    tensor(name + ".weight", "U8", {n, k / 2}).read(0, {bytes, codes});
    tensor(name + ".weight_scale", "U8", {n, k / 32}).read(0, {bytes + codes, codes / 16});
    if (adaptive && std::any_of(bytes + codes, bytes + codes + codes / 16,
                                [](uint8_t e) { return e < 2 || e > 252; }))
      throw std::invalid_argument("unsupported Adaptive MXFP4 scale: " + name);
  }

  metal::MetalBuffer ids, factors, expertInput, expertOutput, expTable;
  std::unordered_map<std::string, metal::MetalBuffer> constants;

  metal::MetalBuffer constant(const std::string &name, uint32_t n, uint32_t taps = 1) {
    if (auto it = constants.find(name); it != constants.end()) return it->second;
    const auto &v = weights(name, n, taps);
    auto buffer = gpu.allocateBuffer(v.size() * 4, metal::BufferStorage::Shared, name);
    std::copy(v.begin(), v.end(), static_cast<float *>(buffer.contents()));
    return constants.emplace(name, std::move(buffer)).first->second;
  }

  void preload() {
    expTable = gpu.allocateBuffer(30001 * 8, metal::BufferStorage::Shared, "exp high/low");
    auto *table = static_cast<float *>(expTable.contents());
    for (int i = -15000; i <= 15000; ++i) {
      const double e = std::exp2(i / 128.);
      *table++ = float(e);
      *table++ = float(e - float(e));
    }
    ids = storage(2 * capacity * layout::routes, "expert IDs and slot maps");
    factors = gpu.allocateBuffer(capacity * layout::routes * 4, metal::BufferStorage::Shared, "expert factors");
    expertInput = storage(capacity * layout::activation / 2, "expert inputs");
    expertOutput = gpu.allocateBuffer(capacity * layout::activation * 4, metal::BufferStorage::Shared, "expert outputs");
    embeddings = load("tok_embeddings", vocab, width, false);
    for (size_t layer = 0; layer < pattern.size(); ++layer) {
      if (pattern[layer] != 'E') continue;
      const auto prefix = "layers." + std::to_string(layer - 1) + ".experts";
      for (bool first : {true, false}) {
        const auto *suffix = first ? ".w1" : ".w2";
        const auto key = prefix + suffix;
        auto bank = gpu.allocateBuffer(512 * expertBytes, metal::BufferStorage::Shared, key);
        auto *base = static_cast<uint8_t *>(bank.contents());
        readers.run(512, [&](size_t i) {
          readExpert(prefix + "." + std::to_string(i) + suffix, first ? 4096 : 768, first ? 768 : 4096,
                     base + i * expertBytes);
        });
        banks.emplace(key, std::move(bank));
      }
    }
  }

  struct Pending {
    std::string name;
    metal::MetalBuffer matrix;
    uint32_t n, k;
  };
  std::vector<Pending> pending;
  SsdReaders readers{10};
  std::shared_ptr<SsdReaders::Batch> reads;

  // Prepare only the ten selected experts. Workers fill disjoint buffers
  // while the host computes the mixer and submits its output projection.
  void startExperts(const std::array<std::string, 10> &names) {
    const auto started = profile.now();
    auto schedule = [&](const std::string &name, uint32_t n, uint32_t k) {
      if (matrices.contains(name)) return;
      const auto bytes = uint64_t{n} * k / 32 * 17;
      auto buffer = gpu.allocateBuffer(bytes, metal::BufferStorage::Shared, name);
      pending.push_back({name, std::move(buffer), n, k});
      profile.loaded += bytes;
    };
    for (const auto &name : names) {
      schedule(name + ".w1", 4096, 768);
      schedule(name + ".w2", 768, 4096);
    }
    if (!pending.empty()) reads = readers.start(pending.size(), [this](size_t i) {
      auto &[name, matrix, n, k] = pending[i];
      readExpert(name, n, k, static_cast<uint8_t *>(matrix.contents()));
    }, readers.readers());
    profile.load += profile.now() - started;
  }

  void finishExperts() {
    if (!reads) return;
    const auto started = profile.now();
    readers.finish(*reads);
    auto failure = reads->failure();
    reads.reset();
    if (failure) std::rethrow_exception(failure);
    for (auto &item : pending) matrices.emplace(std::move(item.name), std::move(item.matrix));
    pending.clear();
    profile.load += profile.now() - started;
  }

  metal::MetalBuffer load(const std::string &name, uint32_t n, uint32_t k, bool scaled) {
    const auto started = profile.now();
    const size_t stride = sizeof(uint16_t) * k;
    auto buffer = gpu.allocateBuffer(n * stride, metal::BufferStorage::Shared, name);
    auto *bytes = static_cast<uint8_t *>(buffer.contents());
    tensor(name + ".weight", "BF16", {n, k}).read(0, {bytes, n * stride});
    if (scaled) {
      const auto &t = tensor(name + ".qscale_weight", "F32", {n, k / 32});
      Row scales(t.bytes / sizeof(float));
      t.read(0, {reinterpret_cast<uint8_t *>(scales.data()), t.bytes});
      auto *w = reinterpret_cast<uint16_t *>(bytes);
      metal::MetalBuffer packed;
      uint8_t *codes = nullptr;
      if (!banks.empty() && !adaptive) {
        packed = gpu.allocateBuffer(scales.size() * 33, metal::BufferStorage::Shared, name);
        codes = static_cast<uint8_t *>(packed.contents());
      }
      constexpr size_t batch = 4096;
      parallelFor((scales.size() + batch - 1) / batch, [&](size_t i, unsigned) {
        const auto end = std::min(scales.size(), (i + 1) * batch);
        for (size_t block = i * batch; block < end; ++block) {
          const float s = scales[block];
          if (!(s > 0) || !std::isfinite(s) || (std::bit_cast<uint32_t>(s) & 0x7fffff))
            throw std::invalid_argument("invalid MXFP8 scale: " + name);
          if (codes || adaptive) {
            const auto exponent = std::bit_cast<uint32_t>(s) >> 23;
            if (exponent < 10 || exponent >= 247) throw std::invalid_argument("unsupported MXFP8 scale: " + name);
          }
          if (codes) {
            codes[scales.size() * 32 + block] = std::bit_cast<uint32_t>(s) >> 23;
            for (size_t j = block * 32; j < (block + 1) * 32; ++j) {
              const float q = e4m3(widenBfloat16(w[j]), s);
              // E4M3 scaled by 2^-8 embeds exactly in binary16, including
              // subnormals. Invert quant_e4m3_pair without rounding again.
              const auto bits = std::bit_cast<uint16_t>(_Float16(q / s * 0x1p-8f));
              codes[j] = ((bits >> 7) & 127) | ((bits >> 8) & 128);
            }
          } else {
            for (auto &value : std::span(w + block * 32, 32))
              value = roundBfloat16(e4m3(widenBfloat16(value), s));
          }
        }
      });
      if (codes) buffer = std::move(packed);
    }
    profile.load += profile.now() - started;
    profile.loaded += n * stride;
    return buffer;
  }

  enum class Mode { BF16, MXFP8, Expert, Float };
  void submit(const metal::CommandGraph &graph, Mode mode, uint32_t n) {
    const auto started = profile.now();
    const auto timing = gpu.submitCommandAsync(graph.dispatches()).wait();
    if (profile.enabled) {
      profile.submit += profile.now() - started;
      ++profile.commands;
      profile.dispatches += graph.dispatches().size();
      profile.gpu += timing.gpuSeconds * 1000;
      if (mode == Mode::Expert) profile.expertGpu += timing.gpuSeconds * 1000;
      if (n == vocab) profile.headGpu += timing.gpuSeconds * 1000;
    }
  }

  const metal::MetalBuffer &matrix(const std::string &name, uint32_t n, uint32_t k, Mode mode) {
    if (mode == Mode::Expert) return matrices.at(name);
    auto it = matrices.find(name);
    if (it == matrices.end())
      it = matrices.emplace(name, load(name, n, k, mode == Mode::MXFP8)).first;
    return it->second;
  }

  metal::MetalBuffer prepare(Row x, Mode mode, uint32_t offset = 0) {
    const auto started = profile.now();
    if (mode == Mode::Expert || mode == Mode::MXFP8) quantize(x);
    auto slice = gpu.view(input, offset * 2, x.size() * 2);
    std::ranges::transform(x, static_cast<uint16_t *>(slice.contents()), roundBfloat16);
    profile.quant += profile.now() - started;
    return slice;
  }

  void project(metal::CommandGraph &graph, const metal::MetalBuffer &x, const std::string &name,
               uint32_t n, Mode mode, uint32_t offset = 0) {
    auto y = gpu.view(output, offset * 4, n * 4);
    const uint32_t k = x.sizeBytes() / 2;
    const auto &w = matrix(name, n, k, mode);
    ops::addNanoGemv(graph, x, w, y, n, mode == Mode::Expert);
  }

  metal::MetalBuffer projectionRows(uint32_t offset, uint32_t n) {
    return gpu.view(output, offset * 4, ops::rowBytes(capacity, layout::projection, n, 4));
  }

  // Bind the whole row extent for both graphs. The projection width is
  // independent of the activation stride used for an eight-row tile.
  void gpuProject(uint32_t k, const std::string &name, uint32_t n, Mode mode, uint32_t offset = 0) {
    const auto &w = matrix(name, n, k, mode);
    // The router and vocabulary consume FP32. Every other projection
    // feeds a BF16 conversion, including the input to block activation.
    if (adaptive && mode != Mode::Float && !name.ends_with(".gate")) {
      ops::addNanoAdaptiveDense(decode, input, w, projectionRows(offset, n), n, k);
      return;
    }
    decode.add(mode == Mode::MXFP8 ? "nano_gemv_mxfp8" : "nano_gemv_bf16",
               {input, w, projectionRows(offset, n)}, k, {n / 8, 1, 1}, {256, 1, 1});
  }

  Row result(uint32_t n, uint32_t offset = 0, bool round = true) {
    auto *y = static_cast<float *>(output.contents()) + offset;
    Row row(y, y + n);
    if (round) std::ranges::transform(row, row.begin(), bf);
    return row;
  }

  Row linear(const std::string &name, Row x, uint32_t n, Mode mode = Mode::BF16) {
    metal::CommandGraph graph;
    project(graph, prepare(std::move(x), mode), name, n, mode);
    submit(graph, mode, n);
    return result(n, 0, mode != Mode::Float);
  }

  // Project one input into disjoint output slices with one host round trip.
  struct Target {
    std::string name;
    uint32_t size;
    Row &row;
  };

  struct Route {
    std::string prefix;
    Row shortcut, latent;
    std::array<std::string, 10> names;
    std::array<float, 10> factors;
  };

  void mixerInputs(Route &route, const Row &x, Mode mode, std::initializer_list<Target> targets) {
    auto common = prepare(x, mode);
    metal::CommandGraph graph(targets.size());
    uint32_t offset = 0;
    for (const auto &t : targets) {
      project(graph, common, t.name, t.size, mode, offset);
      offset += t.size;
    }
    // The shortcut reads the pre-mixer streams. Its router and latent
    // projection can run alongside the mixer, using disjoint scratch.
    if (!route.shortcut.empty()) {
      auto shortcut = prepare(std::move(route.shortcut), Mode::BF16, width);
      project(graph, shortcut, route.prefix + "gate", 512, Mode::BF16, offset);
      project(graph, shortcut, route.prefix + "routed_expert_down_proj", 768, Mode::BF16, offset + 512);
      submit(graph, mode, offset + 1280);
      selectExperts(route, result(512, offset, false));
      route.latent = result(768, offset + 512);
    } else {
      submit(graph, mode, offset);
    }
    offset = 0;
    for (const auto &t : targets) {
      t.row = result(t.size, offset);
      offset += t.size;
    }
  }

  Row read(View streams, const std::string &reader, const std::string &normalizer) {
    Row x(width);
    const auto &logits = weights(reader + ".read_logit", 3);
    for (int s = 0; s < 3; ++s) {
      const float mix = bf(sigmoid(logits[s]));
      for (int j = 0; j < width; ++j) x[j] += streams[s * width + j] * mix;
    }
    std::ranges::transform(x, x.begin(), bf);
    norm(x, weights(normalizer + ".weight", width));
    return x;
  }

  void write(Row &streams, View update, const std::string &writer) {
    const auto &gain = weights(writer + ".write_logit", 3);
    const auto &forget = weights(writer + ".discount.retention_logit", 3);
    for (int s = 0; s < 3; ++s) {
      const float retention = 1.f - .1f * sigmoid(-forget[s]), factor = 2.f * sigmoid(gain[s]);
      for (int j = 0; j < width; ++j) {
        float &v = streams[s * width + j];
        v = bf(std::fma(update[j], factor, v * retention));
      }
    }
  }

  Row conv(const std::string &name, Row x, Row &history) {
    const auto &w = weights(name + "_conv1d.weight", x.size(), 4);
    history.resize(3 * x.size());
    for (size_t i = 0; i < x.size(); ++i) {
      float *h = history.data() + 3 * i;
      const float *f = w.data() + 4 * i;
      const float y = h[0] * f[0] + h[1] * f[1] + h[2] * f[2] + x[i] * f[3];
      h[0] = h[1];
      h[1] = h[2];
      h[2] = x[i];
      x[i] = bf(y * sigmoid(y));
    }
    return x;
  }

  Row gdp(const std::string &p, const Row &x, State &state, Route &route) {
    constexpr int heads = 24, dk = 128, dv = 64, steps = 3;
    Row q, k, v, beta, dt, gate;
    mixerInputs(route, x, Mode::BF16, {{p + "wq", heads * dk, q}, {p + "wk", heads * steps * dk, k},
                             {p + "wv", heads * steps * dv, v}, {p + "w_beta", heads * steps, beta},
                             {p + "w_decay", heads, dt}, {p + "wo_gate", heads * dv, gate}});
    q = conv(p + "q", std::move(q), state.q);
    k = conv(p + "k", std::move(k), state.k);
    v = conv(p + "v", std::move(v), state.v);
    const auto &bias = weights(p + "decay.dt_bias", heads);
    const auto &a = weights(p + "decay.A_log", heads);
    const auto &scale = weights(p + "o_norm.weight", heads * dv);
    const auto started = profile.now();
    state.recurrent.resize(heads * dv * dk);
    for (int h = 0; h < heads; ++h) {
      const float t = dt[h] + bias[h];
      const float decay = std::exp(-std::exp(a[h]) * (t > 20 ? t : std::log1p(std::exp(t))));
      auto matrix = std::span(state.recurrent).subspan(h * dk * dv, dk * dv);
      // Store [key, value] so independent values vectorize without
      // reassociating the 128 terms of each dot product.
      auto product = [&](View vector) {
#pragma clang fp contract(off)
        std::array<float, dv> sums{};
        for (int i = 0; i < dk; ++i)
          for (int j = 0; j < dv; ++j) sums[j] += matrix[i * dv + j] * vector[i];
        return sums;
      };
      for (float &z : matrix) z *= decay;
      // Only the first update decays the state. The query reads after all three.
      for (int step = h * steps; step < (h + 1) * steps; ++step) {
        auto key = std::span(k).subspan(step * dk, dk);
        const float inv = 1.f / std::sqrt(dot(key, key) + 1e-6f);
        for (float &z : key) z *= inv;
        const float strength = sigmoid(beta[step]);
        auto delta = product(key);
        for (int j = 0; j < dv; ++j) delta[j] = strength * (v[step * dv + j] - delta[j]);
        for (int i = 0; i < dk; ++i)
          for (int j = 0; j < dv; ++j) matrix[i * dv + j] += delta[j] * key[i];
      }
      auto query = View(q).subspan(h * dk, dk);
      const float inv = 1.f / std::sqrt((dot(query, query) + 1e-6f) * dk);
      auto y = std::span(gate).subspan(h * dv, dv);
      const auto response = product(query);
      for (int j = 0; j < dv; ++j)
        y[j] = bf(response[j] * inv) * (y[j] * sigmoid(y[j]));
      norm(y, View(scale).subspan(h * dv, dv));
    }
    profile.gdp += profile.now() - started;
    return linear(p + "wo", gate, width);
  }

  Row attention(const std::string &p, const Row &x, State &state, Route &route) {
    constexpr int heads = 16, dim = 256;
    Row q;
    mixerInputs(route, x, Mode::MXFP8, {{p + "wq", heads * dim, q}, {p + "wk", dim, state.keys.emplace_back()},
                              {p + "wv", dim, state.values.emplace_back()}});
    const auto started = profile.now();
    quantize(state.keys.back(), 128);
    quantize(state.values.back(), 128);
    // NoPE. Within DSA top-k every causal position is visible.
    Row scores(state.keys.size()), y(heads * dim);
    for (int h = 0; h < heads; ++h) {
      auto query = View(q).subspan(h * dim, dim);
      for (size_t t = 0; t < scores.size(); ++t) scores[t] = dot(query, state.keys[t]) / std::sqrt(float(dim));
      auto out = std::span(y).subspan(h * dim, dim);
      float maximum = -std::numeric_limits<float>::infinity(), total = 0;
      // The reference accumulates 64 keys at a time. Only the numerator
      // rounds the unnormalized probabilities to BF16 before the V product.
      for (size_t first = 0; first < scores.size(); first += 64) {
        auto tile = View(scores).subspan(first, std::min<size_t>(64, scores.size() - first));
        const float next = std::max(maximum, std::ranges::max(tile));
        const float rescale = std::exp(maximum - next);
        maximum = next;
        total *= rescale;
        for (float &z : out) z *= rescale;
        for (size_t t = 0; t < tile.size(); ++t) {
          const float prob = std::exp(tile[t] - maximum);
          total += prob;
          const float rounded = bf(prob);
          for (int j = 0; j < dim; ++j) out[j] += rounded * state.values[first + t][j];
        }
      }
      for (float &z : out) z = bf(z / total);
    }
    profile.attention += profile.now() - started;
    return linear(p + "wo", y, width, Mode::MXFP8);
  }

  void activate(metal::CommandGraph &graph, uint32_t count, bool expert) {
    ops::addNanoActivation(graph, output, input, count, expert);
  }

  void ffn(metal::CommandGraph &graph, const std::string &p, const Row &x, uint32_t hidden) {
    project(graph, prepare(x, Mode::MXFP8), p + ".w1", hidden, Mode::MXFP8);
    activate(graph, hidden, false);
    project(graph, gpu.view(input, 0, hidden * 2), p + ".w2", width, Mode::MXFP8);
  }

  void selectExperts(Route &route, Row scores) {
    const auto &p = route.prefix;
    std::ranges::transform(scores, scores.begin(), sigmoid);
    const auto &bias = weights(p + "router_biases", 512);
    std::array<int, 512> ids;
    std::iota(ids.begin(), ids.end(), 0);
    std::partial_sort(ids.begin(), ids.begin() + 10, ids.end(), [&](int a, int b) {
      const auto left = scores[a] + bias[a], right = scores[b] + bias[b];
      return left == right ? a < b : left > right;
    });
    // Bias selects experts but does not enter their normalized weights.
    float total = 0;
    for (int i = 0; i < 10; ++i) total += scores[ids[i]];
    for (int i = 0; i < 10; ++i) {
      route.names[i] = p + "experts." + std::to_string(ids[i]);
      route.factors[i] = scores[ids[i]] / total * 3.16f;
    }
    startExperts(route.names);
  }

  Row moe(const std::string &p, const Row &x, Route &route) {
    // The activation reuses the latent buffer after all ten readers finish.
    // Keep reduction on the host in the original routing order.
    const auto &names = route.names;
    metal::CommandGraph graph(21);
    auto common = prepare(std::move(route.latent), Mode::Expert);
    finishExperts();
    for (int i = 0; i < 10; ++i) {
      project(graph, common, names[i] + ".w1", 4096, Mode::Expert, i * 4096);
    }
    activate(graph, 10 * 4096, true);
    for (int i = 0; i < 10; ++i)
      project(graph, gpu.view(input, i * 4096 * 2, 4096 * 2), names[i] + ".w2", 768, Mode::Expert, i * 768);
    submit(graph, Mode::Expert, 768);
    Row sum(768);
    for (int i = 0; i < 10; ++i) {
      const auto *y = static_cast<const float *>(output.contents()) + i * 768;
      const float factor = route.factors[i];
      for (int j = 0; j < 768; ++j) sum[j] += factor * bf(y[j]);
    }
    std::ranges::transform(sum, sum.begin(), bf);
    norm(sum, weights(p + "routed_expert_norm.weight", 768));
    // The shared FFN uses the first 4096 elements of each scratch buffer.
    metal::CommandGraph combine(4);
    ffn(combine, p + "shared_experts", x, 4096);
    project(combine, prepare(std::move(sum), Mode::BF16, 4096), p + "routed_expert_up_proj", width, Mode::BF16, 4096);
    submit(combine, Mode::BF16, width);
    auto routed = result(width, 4096);
    auto shared = result(width);
    for (int j = 0; j < width; ++j) routed[j] += shared[j];
    return routed;
  }

  using Buffer = metal::MetalBuffer;
  using Graph = metal::CommandGraph;
  Graph decode{1200};
  Graph advance;
  // About 1 ms of work to cover host readback and submission. Only the
  // next iteration's private state is touched while the CPU reads winner.
  static constexpr size_t ahead = 64;
  std::vector<metal::ComputeDispatch> advancingHead;
  // Copies share bindings and parameter storage with the immutable decode graph.
  std::vector<metal::ComputeDispatch> prefill;
  Graph extra;
  Buffer params, scores, groups, indirect;
  uint32_t capacity = 1, window = 1, preparedRows = 0;
  size_t prefillBody = 0;
  bool useTensor = false, mpp = false, fast = false, adaptive = false;
  Buffer position, streams, scratch, trace, winner;
  uint32_t stepIndex = 0;
  size_t body = 0;

  Buffer storage(size_t count, const std::string &name) {
    auto b = gpu.allocateBuffer(count * 4, metal::BufferStorage::Shared, name);
    std::fill_n(static_cast<float *>(b.contents()), count, 0.f);
    return b;
  }

  void gpuNorm(const Buffer &x, const std::string &name, uint32_t n, uint32_t groups, bool quant) {
    decode.add("nano_norm", {x, constant(name + ".weight", n * groups), input},
               std::array<uint32_t, 2>{n, quant}, {groups, 1, 1}, {256, 1, 1});
  }

  std::array<float, 4> readerMix(const std::string &reader, bool quant) {
    const auto &logits = weights(reader + ".read_logit", 3);
    std::array<float, 4> mix{};
    for (int j = 0; j < 3; ++j) mix[j] = bf(sigmoid(logits[j]));
    mix[3] = float(quant);
    return mix;
  }

  void gpuRead(const std::string &reader, const std::string &normName, bool quant) {
    const auto mix = readerMix(reader, quant);
    decode.add("nano_read_norm", {streams, constant(normName + ".weight", width), input}, mix, {1, 1, 1});
  }

  void gpuWrite(const std::string &writer, bool routed) {
    const auto &gain = weights(writer + ".write_logit", 3);
    const auto &forget = weights(writer + ".discount.retention_logit", 3);
    std::array<std::array<float, 4>, 3> params{};
    for (int j = 0; j < 3; ++j)
      params[j] = {2.f * sigmoid(gain[j]), 1.f - .1f * sigmoid(-forget[j]), float(routed), 0};
    decode.add("nano_write", {streams, output, projectionRows(4096, width)}, params, {36, 1, 1});
  }

  // Adjacent projections consume the same activation and write consecutive
  // columns. Load their checkpoint rows directly into a single BF16 matrix.
  void projectTogether(const Buffer &source, const std::string &p,
                       std::initializer_list<std::pair<const char *, uint32_t>> parts) {
    uint32_t rows = 0;
    for (const auto &part : parts) rows += part.second;
    auto packed = gpu.allocateBuffer(size_t(rows) * width * 2, metal::BufferStorage::Shared, p + "projections");
    auto *dst = static_cast<uint8_t *>(packed.contents());
    for (auto [name, n] : parts) {
      const auto bytes = size_t(n) * width * 2;
      tensor(p + name + ".weight", "BF16", {n, width}).read(0, {dst, bytes});
      dst += bytes;
    }
    decode.add("nano_gemv_bf16", {source, packed, projectionRows(0, rows)}, uint32_t(width),
               {rows / 8, 1, 1}, {256, 1, 1});
  }

  void gpuGdp(const std::string &p) {
    const std::initializer_list<std::pair<const char *, uint32_t>> parts = {
        {"wq", 3072}, {"wk", 9216}, {"wv", 4608}, {"w_beta", 72}, {"w_decay", 24}, {"wo_gate", 1536}};
    if (fast) {
      projectTogether(input, p, parts);
    } else {
      uint32_t offset = 0;
      for (auto [name, n] : parts) {
        gpuProject(width, p + name, n, Mode::BF16, offset);
        offset += n;
      }
    }
    // Q, K and V are contiguous and have identical convolution geometry.
    constexpr uint32_t channels = 3072 + 9216 + 4608;
    auto taps = storage(channels * 4, "QKV conv weights");
    auto *dst = static_cast<float *>(taps.contents());
    for (auto [name, n] : {std::pair{"q", 3072u}, {"k", 9216u}, {"v", 4608u}}) {
      const auto &w = weights(p + name + "_conv1d.weight", n, 4);
      dst = std::copy(w.begin(), w.end(), dst);
    }
    decode.add("nano_conv", {output, storage(channels * 4, "conv history"), taps, expTable, position},
               {channels / 256, 1, 1});
    // dt is BF16. Tabulate the host softplus and double exponential for
    // every possible input so recurrent decay never depends on GPU libm.
    auto decays = storage(24 * 65536, "GDP decay");
    const auto &bias = weights(p + "decay.dt_bias", 24);
    const auto &a = weights(p + "decay.A_log", 24);
    parallelFor(24, [&](size_t h, unsigned) {
      auto *dst = static_cast<float *>(decays.contents()) + h * 65536;
      for (int i = 0; i < 65536; ++i) {
        const float t = widenBfloat16(i) + bias[h];
        dst[i] = std::exp(-std::exp(a[h]) * (t > 20 ? t : std::log1p(std::exp(t))));
      }
    });

    decode.add("nano_gdp_prepare", {output, params, decays, expTable}, {3, 1, 1}, {32, 1, 1});
    decode.add("nano_gdp", {output, params, storage(24 * 8192, "GDP state"), scratch, expTable, position},
               {48, 1, 1}, {32, 1, 1});
    gpuNorm(scratch, p + "o_norm", 64, 24, false);
    gpuProject(1536, p + "wo", width, Mode::BF16);
  }

  // All eight layers share transient scores and selected positions. Each
  // layer owns its KV and index keys for the entire sequence.
  uint32_t cacheRows;
  Buffer indexScores, selected, radix;

#include "NanoIndexer.inc"

  void gpuAttention(const std::string &p) {
    if (cacheRows > topK) {
      auto index = gpuIndexer(p, cacheRows);
      decode.add("nano_index_decode", {index.q, index.k, index.weights, position, indexScores},
                 cacheRows, {cacheRows / 16, 1, 1}, {32, 1, 1});
      if (cacheRows >= 32768) {
        const uint32_t chunks = (cacheRows + topK - 1) / topK;
        if (!radix) radix = storage(2 + chunks * 256, "decode radix histograms");
        for (uint32_t shift : {24u, 16u, 8u, 0u}) {
          decode.add("nano_digit", {indexScores, position, radix}, shift, {chunks, 1, 1});
          decode.add("nano_cut", {position, radix}, shift, {1, 1, 1});
        }
        decode.add("nano_count", {indexScores, position, radix}, {chunks, 1, 1});
        decode.add("nano_scatter", {indexScores, position, radix, selected}, {chunks, 1, 1});
      } else {
        decode.add("nano_select", {indexScores, position, selected}, cacheRows, {1, 1, 1}, {512, 1, 1});
      }
    }
    gpuProject(width, p + "wq", 4096, Mode::MXFP8);
    gpuProject(width, p + "wk", 256, Mode::MXFP8, 4096);
    gpuProject(width, p + "wv", 256, Mode::MXFP8, 4352);
    auto cache = storage(cacheRows * 256, "BF16 KV cache");

    decode.add("nano_kv", {output, cache, position}, {4, 1, 1}, {128, 1, 1});
    decode.add("nano_scores", {output, cache, position, scores, selected}, {topK / 16, 1, 1});
    decode.add("nano_attention", {scores, cache, position, input, expTable, selected}, {16, 1, 1});
    gpuProject(4096, p + "wo", width, Mode::MXFP8);
  }

  void buildGraph(bool observe) {
    // Only the recurrent state and KV cache survive a layer boundary.
    params = storage(capacity * layout::parameters, "GDP parameters");
    // W2 consumes the last expert input before either mixer runs. Fast
    // attention needs scores only for decode and tails shorter than 32.
    const auto scoreFloats = (fast ? std::min(capacity, 31u) : capacity) * layout::scores;
    scores = scoreFloats <= capacity * layout::activation / 2 ? expertInput : storage(scoreFloats, "attention scores");
    if (capacity > layout::rows && !adaptive) {
      const auto slots = mpp ? 2 * nano_grouped::capacity(capacity, 32) : nano_grouped::capacity(capacity, 8);
      groups = storage(slots * sizeof(nano_grouped::Group) / 4, "expert groups");
      indirect = storage(6, "expert grids");
    }
    if (cacheRows > topK) {
      indexScores = storage(size_t(capacity) * cacheRows, "DSA scores");
      selected = storage(capacity * topK, "DSA indices");
    } else {
      selected = storage(1, "unused dense indices");
    }
    position = storage(2 + capacity, "prompt start, count and IDs");
    streams = storage(capacity * layout::streams, "residuals");
    scratch = storage(capacity * layout::scratch, "normalization");
    if (observe) trace = storage(capacity * layout::trace, "trace");
    decode.add("nano_embed", {embeddings, position, streams}, {36, 1, 1});
    for (size_t i = 0; i < pattern.size(); ++i) {
      const char kind = pattern[i];
      const bool mixer = kind == 'M' || kind == '*';
      const std::string p = "layers." + std::to_string(kind == 'E' ? i - 1 : i) + ".";
      const auto branch = p + (mixer ? "attention" : "ffn");
      const bool quant = kind != 'M' && (kind != '*' || cacheRows <= topK);
      const bool shortcut = mixer && pattern[i + 1] == 'E';
      if (shortcut) {
        if (fast) {
          // Both readers see the same residual. The latent replaces the
          // shortcut only after gate/down, leaving the mixer input live.
          const std::array mixes{readerMix(p + "shortcut_moe_reader", false),
                                 readerMix(branch + "_connection.reader", quant)};
          decode.add("nano_read_pair", {streams, constant(p + "shortcut_moe_pre_norm.weight", width),
                                        constant(branch + "_norm.weight", width), expertInput, input},
                     mixes, {2, 1, 1});
          projectTogether(expertInput, p, {{"gate", 512}, {"routed_expert_down_proj", 768}});
        } else {
          gpuRead(p + "shortcut_moe_reader", p + "shortcut_moe_pre_norm", false);
          gpuProject(width, p + "gate", 512, Mode::BF16);
          gpuProject(width, p + "routed_expert_down_proj", 768, Mode::BF16, 512);
        }
        ops::addNanoRoutedExperts(decode, output, constant(p + "router_biases", 512), ids, factors, expTable,
                                  projectionRows(512, 768), expertInput, expertOutput, banks.at(p + "experts.w1"),
                                  banks.at(p + "experts.w2"), adaptive);
      }
      if (!(fast && shortcut))
        gpuRead(branch + "_connection.reader", branch + "_norm", quant);
      if (kind == 'M') {
        gpuGdp(p + "attention.");
      } else if (kind == '*') {
        gpuAttention(p + "attention.");
      } else {
        const auto f = p + (kind == 'E' ? "shared_experts" : "ffn.ffn");
        const uint32_t hidden = kind == 'E' ? 4096 : 12288;
        gpuProject(width, f + ".w1", hidden, Mode::MXFP8);
        activate(decode, hidden, false);
        gpuProject(hidden, f + ".w2", width, Mode::MXFP8);
        if (kind == 'E') {
          if (fast) {
            decode.add("nano_sum_norm_f32", {expertOutput, factors, constant(p + "routed_expert_norm.weight", 768),
                                             input}, {1, 1, 1});
          } else {
            ops::addNanoRoutedSum(decode, expertOutput, factors, scratch, adaptive);
            gpuNorm(scratch, p + "routed_expert_norm", 768, 1, false);
          }
          gpuProject(768, p + "routed_expert_up_proj", width, Mode::BF16, 4096);
        }
      }
      gpuWrite(branch + "_connection.writer", kind == 'E');
      if (observe)
        decode.add("nano_snapshot", {streams, gpu.view(trace, i * layout::streams * 4,
                     ops::rowBytes(capacity, layout::trace, layout::streams, 4))}, {36, 1, 1});
    }
    body = decode.dispatches().size();
    gpuRead("wide_residual_readout", "norm", false);
    gpuProject(width, "output", vocab, Mode::Float);
    auto partial = storage(capacity * 512, "logit shard winners");
    winner = storage(capacity, "next token");
    decode.add("nano_argmax", {output, partial, winner}, 0u, {256, 1, 1}, {32, 1, 1});
    decode.add("nano_argmax", {output, partial, winner}, 1u, {1, 1, 1}, {32, 1, 1});
    if (fast && !observe && !std::getenv("SPLASH_NANO_VERIFY_DSA")) {
      advance.add("nano_advance", {winner, position}, {1, 1, 1}, {1, 1, 1});
      const auto head = decode.dispatches().subspan(body);
      advancingHead.assign(head.begin(), head.end());
      advancingHead.push_back(advance.dispatches().front());
      gpu.preparePipelines(advancingHead);
    }
    checkpoint.checkUnchanged();
  }

  void buildPrefill(uint32_t rows, bool observe) {
    const auto work = decode.dispatches();
    prefill.clear();
    extra = Graph(work.size());
    const bool grouped = rows > layout::rows;
    // The compact W2 producer and its reducer share one layout.
    const bool compactW2 = grouped && fast && mpp && gpu.capabilities().gpuClass() == GpuClass::Apple10;
    const uint32_t tile = mpp ? 32 : 8;
    constexpr uint32_t w2 = 12;
    for (size_t i = 0; i < work.size(); ++i) {
      auto d = work[i];
      auto &name = d.pipelineName;
      if (i == body) prefillBody = prefill.size();
      if (i >= body && !observe) {
        // Only the last residual needs a vocabulary projection. Run the
        // original single-row head, with its input rebased to that row.
        if (i == body)
          d.buffers[0].buffer = gpu.view(streams, (rows - 1) * layout::streams * 4, layout::streams * 4);
      } else if (name == "nano_gemv_bf16" || name == "nano_gemv_mxfp8") {
        const bool fp8 = name == "nano_gemv_mxfp8";
        const uint32_t n = d.threadgroups.x * 8;
        if (fast && rows >= 32 && !fp8 && n == 18528) {
          // Keep the 96 beta and decay outputs on their original ordered
          // reduction. Only complete tiles used tensor operations before.
          uint32_t offset = 0;
          for (uint32_t count : {16896u, 96u, 1536u}) {
            auto w = gpu.view(d.buffers[1].buffer, offset * width * 2, count * width * 2);
            if (count == 96)
              extra.add("nano_gemm_bf16", {input, w, projectionRows(offset, count)}, uint32_t(width),
                        {count / 8, (rows + 7) / 8, 1}, {256, 1, 1});
            else
              extra.add("nano_tensor_bf16", {input, w, projectionRows(offset, count)},
                        std::array<uint32_t, 4>{rows, count, width, 0}, {count / 64, (rows + 127) / 128, 1}, {128, 1, 1});
            prefill.push_back(extra.dispatches().back());
            offset += count;
          }
          continue;
        }
        if (useTensor && rows >= 32 && n % 64 == 0 && i < body) {
          const auto k = *static_cast<const uint32_t *>(d.bytes[0].data);
          // Between expert dispatches the latent buffer is idle. Expand
          // packed dense weights there once for all prompt tiles.
          // On short windows the 12288-wide dense FFN needs more space.
          // It has no routed branch, so its FP32 expert output is idle.
          // Shared FFNs must preserve that output through their W2.
          // The macOS 27 target uses Metal 4.1 and rounds packed-path
          // activations to FP16. Preserve its original workspace decision.
          constexpr bool directBF16 = __ENVIRONMENT_MAC_OS_X_VERSION_MIN_REQUIRED__ < 270000;
          const bool wide = directBF16 && (n == 12288 || k == 12288);
          const size_t bytes = size_t(n) * k * sizeof(uint16_t);
          const auto &workspace = wide && bytes > expertInput.sizeBytes() ? expertOutput : expertInput;
          const bool expand = fast && fp8 && rows >= 512 && bytes <= workspace.sizeBytes();
          if (expand) {
            extra.add("nano_expand_mxfp8", {d.buffers[1].buffer, workspace}, n * k,
                      {n * k / (16 * 128), 1, 1}, {128, 1, 1});
            prefill.push_back(extra.dispatches().back());
            d.buffers[1].buffer = workspace;
          }
          const uint32_t height = fp8 && !expand ? 64 : 128;
          extra.add(fp8 && !expand ? "nano_tensor_mxfp8" : "nano_tensor_bf16",
                    {d.buffers[0].buffer, d.buffers[1].buffer, d.buffers[2].buffer},
                    std::array<uint32_t, 4>{rows, n, k, 0}, {n / 64, (rows + height - 1) / height, 1}, {128, 1, 1});
          d = extra.dispatches().back();
        } else {
          if (rows >= 32 && n % 64 == 0) {
            name = fp8 ? "nano_wide_mxfp8" : "nano_wide_bf16";
            d.threadgroups.x = n / 64;
          } else {
            name = fp8 ? "nano_gemm_mxfp8" : "nano_gemm_bf16";
          }
          d.threadgroups.y = (rows + 7) / 8;
        }
      } else if (name == "nano_bank" && grouped) {
        const bool first = d.threadgroups.x == 128;
        if (first) {
          extra.add("nano_regroup", {ids, groups, indirect}, std::array<uint32_t, 4>{rows, tile, 128, w2},
                    {1, 1, 1}, {512, 1, 1});
          prefill.push_back(extra.dispatches().back());
        }
        name = mpp ? "nano_mpp16" : "nano_ordered8";
        d.buffers[3].buffer = groups;
        d.indirectThreadgroups = {indirect, first ? 0u : 12u};
        d.threadgroups = {first ? 128u : w2, nano_grouped::capacity(rows, tile), 1};
        if (mpp) {
          d.threadsPerThreadgroup.x /= 4;
          // Gate/down has retired. Reuse its projection storage for W1
          // so the paired reader's mixer input survives both expert GEMMs.
          d.buffers[first ? 2 : 0].buffer = fast ? output : input;
          if (!first && compactW2) {
            name = "nano_w2_fast";
            d.bytes.clear();
          }
        }
      } else if (compactW2 && name == "nano_sum_norm_f32") {
        name = "nano_sum_norm";
        d.threadgroups.z = rows;
      } else if (grouped && mpp && name == "nano_activation" &&
                 *static_cast<const uint32_t *>(d.bytes[0].data)) {
        continue;
      } else if (name == "nano_write" && fast && rows >= 32) {
        name = "nano_write_fast";
        d.threadgroups = {3, 1, rows};
      } else if (name == "nano_index_decode") {
        name = "nano_index_scores";
        d.threadgroups = {cacheRows / 32, 1, (rows + 7) / 8};
      } else if (name == "nano_digit" || name == "nano_cut" || name == "nano_count") {
        continue;
      } else if (name == "nano_scatter") {
        extra.add("nano_select", {indexScores, position, selected}, cacheRows, {1, 1, rows}, {512, 1, 1});
        d = extra.dispatches().back();
      } else if (name == "nano_scores" && fast && rows >= 32) {
        continue;
      } else if (name == "nano_attention" && fast && rows >= 32) {
        extra.add("nano_attention_fused", {output, d.buffers[1].buffer, position, input, selected},
                  {2, 1, rows}, {32, 1, 1});
        d = extra.dispatches().back();
      } else if (name == "nano_conv" && fast && rows >= 32) {
        name = "nano_conv_window";
        d.threadgroups.x *= 8;
      } else if (name == "nano_gdp_prepare" && fast && rows >= 32) {
        name = "nano_gdp_wy_prepare";
        d.buffers[1].buffer = expertInput;
        d.threadgroups = {24, 1, rows};
      } else if (name == "nano_gdp" && fast && rows >= 32) {
        name = "nano_gdp_wy";
        d.buffers[1].buffer = expertInput;
        d.threadgroups.x = 24 * 16;
      } else if (name != "nano_conv" && name != "nano_gdp") {
        if (name == "nano_bank") name = "nano_bank_gemm";
        d.threadgroups.z = rows;
      }
      prefill.push_back(std::move(d));
    }
    gpu.preparePipelines(prefill);
    preparedRows = rows;
  }

  // Diagnostic only. Compare the first and last sparse query of a window
  // before the next layer reuses the score slab and the selected indices.
  void verifySelection(const metal::ComputeDispatch &d, uint32_t first, uint32_t rows) {
    const auto *q = static_cast<const uint16_t *>(d.buffers[0].buffer.contents());
    const auto *k = static_cast<const uint16_t *>(d.buffers[1].buffer.contents());
    const auto *weights = static_cast<const float *>(d.buffers[2].buffer.contents());
    const auto *scores = static_cast<const float *>(indexScores.contents());
    const auto *ids = static_cast<const uint32_t *>(selected.contents());
    const auto start = first < topK ? topK - first : 0u;
    for (uint32_t r = start; r < rows; ++r) {
      if (r != start && r + 1 != rows) continue;
      const auto n = first + r + 1;
      const auto *s = scores + size_t(r) * cacheRows;
      std::vector<uint32_t> order(n);
      std::iota(order.begin(), order.end(), 0);
      std::vector<double> reference(n);
      double maxError = 0;
      for (uint32_t i = 0; i < n; ++i) {
        double sum = 0, magnitude = 0;
        for (uint32_t h = 0; h < 4; ++h) {
          const auto *query = q + (r * 4 + h) * 128;
          double dot = 0;
          for (uint32_t j = 0; j < 128; ++j) {
            double product = double(widenBfloat16(query[j])) * widenBfloat16(k[i * 128 + j]);
            dot += product;
            magnitude += std::abs(weights[r * 4 + h] * product);
          }
          sum += weights[r * 4 + h] * std::max(dot, 0.);
        }
        reference[i] = sum;
        const double error = std::abs(sum - s[i]);
        // The signed result can cancel. Bound forward error against
        // absolute products, allowing 256 FP32 unit roundoffs.
        if (!std::isfinite(sum) || !std::isfinite(s[i]) || error > 0x1p-16 * magnitude)
          throw std::runtime_error("DSA score outside FP32 reduction bound");
        maxError = std::max(maxError, error);
      }
      auto select = [&](const auto &values) {
        std::partial_sort(order.begin(), order.begin() + topK, order.end(), [&](auto a, auto b) {
          return values[a] == values[b] ? a < b : values[a] > values[b];
        });
        std::sort(order.begin(), order.begin() + topK);
      };
      select(s);
      const auto *actual = ids + r * topK;
      if (!std::equal(order.begin(), order.begin() + topK, actual))
        throw std::runtime_error("DSA causal top-k differs from CPU sort");
      select(reference);
      uint32_t common = 0;
      for (int j = 0; j < topK; ++j)
        common += std::binary_search(order.begin(), order.begin() + topK, actual[j]);
      std::fprintf(stderr, "DSA visible=%u max_error=%.9g fp64_common=%u\n", n, maxError, common);
    }
  }

  int gpuStep(std::span<const int> tokens, bool predict, const ObserveRow &observe, bool more = false) {
    profile = {};
    profile.start = profile.now();
    const uint32_t rows = tokens.size();
    auto *args = static_cast<uint32_t *>(position.contents());
    const bool continuing = gpu.tailFollows() != 0;
    if (!continuing) {
      args[0] = stepIndex;
      args[1] = rows;
      std::copy(tokens.begin(), tokens.end(), args + 2);
    }
    stepIndex += rows;
    auto work = decode.dispatches();
    if (rows > 1) {
      if (preparedRows != rows) buildPrefill(rows, bool(observe));
      work = prefill;
    }
    if (!predict && !observe) work = work.first(rows > 1 ? prefillBody : body);
    const auto started = profile.now();
    metal::CommandTiming timing;
    const bool verify = std::getenv("SPLASH_NANO_VERIFY_DSA") && stepIndex > topK;
    const bool split = !verify && rows > 1 && std::getenv("SPLASH_NANO_KERNEL_PROFILE");
    if (verify) {
      size_t begin = 0, index = 0;
      for (size_t i = 1; i < work.size(); ++i) {
        const auto &name = work[i].pipelineName;
        if (name == "nano_index_scores" || name == "nano_index_decode") index = i;
        if (name != "nano_select" && name != "nano_scatter") continue;
        timing.gpuSeconds += gpu.submitCommandAsync(work.subspan(begin, i + 1 - begin)).wait().gpuSeconds;
        verifySelection(work[index], args[0], rows);
        begin = i + 1;
        ++profile.commands;
      }
      timing.gpuSeconds += gpu.submitCommandAsync(work.subspan(begin)).wait().gpuSeconds;
    } else if (split) {
      std::unordered_map<std::string, double> totals;
      for (const auto &d : work) {
        const double seconds = gpu.submitCommandAsync({&d, 1}).wait().gpuSeconds;
        timing.gpuSeconds += seconds;
        totals[d.pipelineName + "/" + std::to_string(d.threadgroups.x)] += seconds;
      }
      for (auto &[key, seconds] : totals) std::fprintf(stderr, "%s %.3f ms\n", key.c_str(), seconds * 1000);
    } else if (continuing || (more && !advancingHead.empty())) {
      // The head commits before the next prefix. If Metal omits that
      // optional tail, tailFollows() is false and the CPU supplies the
      // normal position and token on the next call.
      const size_t skip = continuing ? ahead : 0;
      const auto head = [&] {
        return more ? metal::Command{advancingHead, {}} : metal::Command{work.subspan(body), {}};
      };
      std::function<metal::Command()> tail;
      if (more) tail = [&] { return metal::Command{work.first(ahead), {}}; };
      timing = gpu.submitCommandPartsAsync({work.subspan(skip, body - skip), {}}, head, {}, tail, continuing).wait();
      profile.dispatches += more;
    } else {
      timing = gpu.submitCommandAsync(work).wait();
    }
    profile.submit = profile.now() - started;
    profile.commands += split ? work.size() : 1;
    profile.dispatches += work.size();
    profile.gpu = timing.gpuSeconds * 1000;
    int next = -1;
    if (predict || observe) {
      for (uint32_t r = 0; r < (observe ? rows : 1u); ++r) {
        const auto id = static_cast<const uint32_t *>(winner.contents())[r];
        if (id >= vocab) throw std::runtime_error("non-finite output logits");
        next = int(id);
        if (!observe) continue;
        auto *data = static_cast<const float *>(trace.contents()) + r * layout::trace;
        for (size_t i = 0; i < pattern.size(); ++i) observe({data + i * layout::streams, layout::streams});
        Row normed(width);
        auto *x = static_cast<const uint16_t *>(input.contents()) + r * layout::activation;
        std::transform(x, x + width, normed.begin(), widenBfloat16);
        observe(normed);
        observe({static_cast<const float *>(output.contents()) + r * layout::projection, vocab});
      }
    }
    profile.report(rows);
    return next;
  }

public:
  Nano(const std::filesystem::path &directory, const std::filesystem::path &library, uint32_t promptRows, uint32_t totalRows)
      : gpu(library.string()), checkpoint(directory), cacheRows((totalRows + 31) / 32 * 32) {
    const auto *mode = std::getenv("SPLASH_NANO_RESIDENT");
    const bool resident = totalRows > topK || (mode && std::string_view(mode) == "1");
    const auto enabled = [](const char *key) {
      const auto value = std::getenv(key);
      return value && std::string_view(value) == "1";
    };
    adaptive = enabled("SPLASH_NANO_ADAPTIVE");
    if (adaptive && (!resident || enabled("SPLASH_NANO_FAST") || enabled("SPLASH_NANO_TENSOR") ||
                     enabled("SPLASH_NANO_MPP")))
      throw std::invalid_argument("Adaptive requires resident mode without FAST, TENSOR or MPP");
    if (resident) {
      window = topK;
      if (const char *v = std::getenv("SPLASH_NANO_WINDOW")) {
        const auto end = v + std::strlen(v);
        const auto result = std::from_chars(v, end, window);
        if (result.ec != std::errc{} || result.ptr != end || !window || window > topK)
          throw std::invalid_argument("expected SPLASH_NANO_WINDOW in 1..2048");
      }
      // Bound the FP32 indexer slab to 2 GiB even at one million keys.
      const uint32_t budgetRows = ((1u << 29) / cacheRows) & ~7u;
      window = std::min({window, promptRows, budgetRows});
      capacity = (window + 7) / 8 * 8;
      fast = enabled("SPLASH_NANO_FAST");
      useTensor = fast || enabled("SPLASH_NANO_TENSOR");
      mpp = fast || enabled("SPLASH_NANO_MPP");
    }
    const uint32_t rows = capacity;
    input = storage(rows * layout::activation / 2, "activation");
    output = storage(rows * layout::projection, "projection");
    if (resident) preload();
  }

  ~Nano() {
    if (reads) readers.stop(*reads);
  }

  bool prepareResident(bool observe) {
    if (banks.empty()) return false;
    buildGraph(observe);
    gpu.preparePipelines(decode.dispatches());
    if (window > 1) buildPrefill(window, observe);
    return true;
  }

  void finishGeneration() { gpu.settleTail(); }

  int promptSteps(std::span<const int> prompt, const ObserveRow &observe) {
    const size_t batch = window;
    int next = -1;
    while (!prompt.empty()) {
      const auto tokens = prompt.first(std::min(prompt.size(), batch));
      prompt = prompt.subspan(tokens.size());
      next = banks.empty() ? step(tokens.front(), prompt.empty(), observe) : gpuStep(tokens, prompt.empty(), observe);
    }
    return next;
  }

  int step(int token, bool predict, const ObserveRow &observe, bool more = false) {
    if (!banks.empty()) return gpuStep({&token, 1}, predict, observe, more);
    profile = {};
    profile.start = profile.now();
    std::array<uint16_t, width> embedding;
    tensor("tok_embeddings.weight", "BF16", {vocab, width})
        .read(token * sizeof(embedding), {reinterpret_cast<uint8_t *>(embedding.data()), sizeof(embedding)});
    Row streams(3 * width);
    Route route;
    for (int s = 0; s < 3; ++s) std::ranges::transform(embedding, streams.begin() + s * width, widenBfloat16);
    for (size_t i = 0; i < pattern.size(); ++i) {
      const char kind = pattern[i];
      const bool mixer = kind == 'M' || kind == '*';
      const std::string p = "layers." + std::to_string(kind == 'E' ? i - 1 : i) + ".";
      const auto branch = p + (mixer ? "attention" : "ffn");
      auto x = read(streams, branch + "_connection.reader", branch + "_norm");
      // The routed branch reads before the mixer, the shared branch after.
      if (mixer) {
        route = {};
        if (pattern[i + 1] == 'E') {
          route.prefix = p;
          route.shortcut = read(streams, p + "shortcut_moe_reader", p + "shortcut_moe_pre_norm");
        }
      }
      Row update;
      switch (kind) {
      case 'M': update = gdp(p + "attention.", x, states[i], route); break;
      case '*': update = attention(p + "attention.", x, states[i], route); break;
      case '-': {
        metal::CommandGraph graph(3);
        ffn(graph, p + "ffn.ffn", x, 12288);
        submit(graph, Mode::MXFP8, width);
        update = result(width);
        break;
      }
      case 'E': update = moe(p, x, route); break;
      }
      write(streams, update, branch + "_connection.writer");
      if (observe) observe(streams);
    }
    checkpoint.checkUnchanged();
    if (!predict && !observe) {
      profile.report();
      return -1;
    }
    auto x = read(streams, "wide_residual_readout", "norm");
    auto logits = linear("output", x, vocab, Mode::Float);
    if (!std::ranges::all_of(logits, [](float v) { return std::isfinite(v); }))
      throw std::runtime_error("non-finite output logits");
    if (observe) {
      observe(x);
      observe(logits);
    }
    const int next = std::ranges::max_element(logits) - logits.begin();
    profile.report();
    return next;
  }

  double allocatedGiB() const { return gpu.memoryStats().allocatedBytes / double(1ULL << 30); }
};

} // namespace

void generateTextSequence(const std::filesystem::path &directory, const std::filesystem::path &library,
                          std::span<const int> prompt, int limit, int eos, const std::function<void(int)> &emit,
                          const ObserveRow &observe) {
  if (prompt.empty() || limit <= 0 || prompt.size() + limit > nanoContext || eos < 0 || eos >= vocab ||
      std::ranges::any_of(prompt, [](int t) { return t < 0 || t >= vocab; }))
    throw std::invalid_argument("expected valid token IDs and at most 1048576 tokens including generation");
  checkConfig(directory);
  const auto start = AwakeClock::now();
  Nano model(directory, library, prompt.size(), prompt.size() + limit);
  const bool resident = model.prepareResident(bool(observe));
  const auto prepared = AwakeClock::now();
  int next = model.promptSteps(prompt, observe);
  const auto first = AwakeClock::now();
  if (resident && std::getenv("SPLASH_NANO_PROFILE"))
    std::fprintf(stderr, "resident setup=%.6f prefill=%.6f tokens=%zu\n",
                 std::chrono::duration<double>(prepared - start).count(),
                 std::chrono::duration<double>(first - prepared).count(), prompt.size());
  emit(next);
  int count = 1;
  while (count < limit && next != eos) {
    next = model.step(next, true, {}, count + 1 < limit);
    emit(next);
    ++count;
  }
  model.finishGeneration();
  const double decode = millisecondsSince(first) / 1000;
  std::fprintf(stderr, "prompt %zu tokens, first token %.3f s incl. load, decode %d tokens in %.3f s, Metal %.2f GiB\n",
               prompt.size(), std::chrono::duration<double>(first - start).count(), count - 1, decode, model.allocatedGiB());
}

} // namespace splash::model
