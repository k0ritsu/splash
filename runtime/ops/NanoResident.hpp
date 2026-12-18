#pragma once

#include "ops/NanoActivation.hpp"

namespace splash::ops {

// One 32-lane SIMD group per Adaptive dot, four outputs per threadgroup.
// The interval bound assumes complete 256-element steps and K <= 12288.
inline void addNanoAdaptiveDense(metal::CommandGraph &graph, const metal::MetalBuffer &input,
                                 const metal::MetalBuffer &weights, metal::MetalBuffer output,
                                 uint32_t n, uint32_t k) {
  if (!k || k % 256 || k > 12288 || !n || n % 4)
    throw std::invalid_argument("invalid Adaptive projection shape");
  requireBytes(input, k * sizeof(uint16_t), "Adaptive input");
  requireBytes(weights, uint64_t{n} * k * sizeof(uint16_t), "Adaptive weights");
  requireBytes(output, n * sizeof(float), "Adaptive output");
  graph.add("nano_adaptive_dense", {input, weights, std::move(output)}, k, {n / 4, 1, 1}, {128, 1, 1});
}

inline void addNanoRoutedExperts(metal::CommandGraph &graph, const metal::MetalBuffer &logits,
                                 const metal::MetalBuffer &bias, const metal::MetalBuffer &ids,
                                 const metal::MetalBuffer &factors, const metal::MetalBuffer &expTable,
                                 metal::MetalBuffer latent, const metal::MetalBuffer &input,
                                 const metal::MetalBuffer &output, const metal::MetalBuffer &w1,
                                 const metal::MetalBuffer &w2, bool adaptive) {
  graph.add("nano_route", {logits, bias, ids, factors, expTable}, {1, 1, 1}, {32, 1, 1});
  graph.add("nano_latent", {std::move(latent), input, ids}, {3, 1, 1});
  const auto bank = adaptive ? "nano_adaptive_bank" : "nano_bank";
  graph.add(bank, {input, w1, output, ids}, 768u, {adaptive ? 1024u : 128u, 10, 1}, {128, 1, 1});
  addNanoActivation(graph, output, input, 40960, true);
  graph.add(bank, {input, w2, output, ids}, 4096u, {adaptive ? 192u : 96u, 10, 1},
            {adaptive ? 128u : 256u, 1, 1});
}

inline void addNanoRoutedSum(metal::CommandGraph &graph, const metal::MetalBuffer &output,
                             const metal::MetalBuffer &factors, const metal::MetalBuffer &scratch, bool adaptive) {
  graph.add(adaptive ? "nano_adaptive_sum" : "nano_sum", {output, factors, scratch}, {3, 1, 1});
}

} // namespace splash::ops
