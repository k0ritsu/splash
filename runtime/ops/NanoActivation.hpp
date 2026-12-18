#pragma once

#include "metal/CommandGraph.hpp"
#include "ops/BufferExtent.hpp"

#include <cstdint>
#include <stdexcept>
#include <utility>

namespace splash::ops {

// NemoChonk FFN: FP32 first projection to MXFP8-rounded BF16 second projection input.
inline void addNanoActivation(metal::CommandGraph &graph, metal::MetalBuffer x, metal::MetalBuffer y,
                              uint32_t count, bool expert) {
  if (!count || count % 32) throw std::invalid_argument("invalid Nano activation count");
  requireBytes(x, count * sizeof(float), "Nano activation input");
  requireBytes(y, count * sizeof(uint16_t), "Nano activation output");
  graph.add("nano_activation", {std::move(x), std::move(y)}, uint32_t{expert}, {count / 32, 1, 1}, {32, 1, 1});
}

} // namespace splash::ops
