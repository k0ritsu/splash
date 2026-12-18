#pragma once

#include "metal/CommandGraph.hpp"
#include "ops/BufferExtent.hpp"

#include <cstdint>
#include <stdexcept>
#include <utility>

namespace splash::ops {

// MXFP4 stays in checkpoint order, with all codes followed by all scales.
inline void addNanoGemv(metal::CommandGraph &graph, metal::MetalBuffer input, const metal::MetalBuffer &weights,
                        metal::MetalBuffer output, uint32_t n, bool expert) {
  const uint32_t k = input.sizeBytes() / 2;
  if (!n || n % 8 || !k || k % 64) throw std::invalid_argument("invalid Nano GEMV projection");
  const uint64_t count = uint64_t{n} * k;
  requireBytes(weights, expert ? count / 32 * 17 : count * 2, "Nano GEMV weights");
  requireBytes(output, uint64_t{n} * sizeof(float), "Nano GEMV output");
  graph.add(expert ? "nano_gemv_mxfp4" : "nano_gemv_bf16",
            {std::move(input), weights, std::move(output)}, k, {n / 8, 1, 1}, {256, 1, 1});
}

} // namespace splash::ops
