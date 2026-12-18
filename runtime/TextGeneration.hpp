#pragma once

#include <filesystem>
#include <functional>
#include <span>

namespace splash::model {

inline constexpr unsigned nanoContext = 1u << 20;

// A single text sequence. The optional observer receives the residual streams
// after each sublayer, then the final norm and logits, for numerical checks.
using ObserveRow = std::function<void(std::span<const float>)>;
void generateTextSequence(const std::filesystem::path &directory, const std::filesystem::path &library,
                          std::span<const int> prompt, int limit, int eos, const std::function<void(int)> &emit,
                          const ObserveRow &observe = {});

} // namespace splash::model
