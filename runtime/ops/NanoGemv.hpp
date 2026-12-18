#pragma once

#include "metal/CommandGraph.hpp"
#include "ops/BufferExtent.hpp"
#include "ops/Weights.hpp"

#include <cstdint>
#include <stdexcept>
#include <utility>

namespace splash::ops {

// One BF16 activation row times native weight rows, with FP32 results.
inline void addNanoGemv(metal::CommandGraph &graph, metal::MetalBuffer input, const QuantizedSegment &weights,
                        metal::MetalBuffer output) {
  const uint32_t n = weights.outputSize, k = weights.inputSize;
  const bool bf16 = weights.formatId == GGUF_FMT_BF16;
  if (!weights.isFloat() || (!bf16 && weights.formatId != GGUF_FMT_MXFP4) || !n || n % 8 || !k || k % 64)
    throw std::invalid_argument("invalid Nano GEMV projection");
  requireBytes(input, uint64_t{k} * sizeof(uint16_t), "Nano GEMV input");
  requireBytes(weights.plane0, uint64_t{n} * QuantizedSegment::rowBytes(weights.formatId, k), "Nano GEMV weights");
  requireBytes(output, uint64_t{n} * sizeof(float), "Nano GEMV output");
  graph.add(bf16 ? "nano_gemv_bf16" : "nano_gemv_mxfp4",
            {std::move(input), weights.plane0, std::move(output)}, k, {n / 8, 1, 1}, {256, 1, 1});
}

} // namespace splash::ops
