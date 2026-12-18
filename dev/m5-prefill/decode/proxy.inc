// Diagnostic only. Tile one real prompt's index and KV planes to exercise
// the full working set. Scores repeat, so never use this for quality.
if (std::getenv("NANO_PROXY") && stepIndex == 2048 && rows == 1) {
  for (const auto &d : decode.dispatches()) {
    const auto &name = d.pipelineName;
    if (name != "nano_index_decode" && name != "nano_kv") continue;
    auto *ptr = static_cast<unsigned char *>(d.buffers[1].buffer.contents());
    const size_t bytes = 2048 * (name == "nano_kv" ? 1024 : 256);
    for (size_t j = 1; j < 128; ++j) std::memcpy(ptr + j * bytes, ptr, bytes);
  }
  stepIndex = 262144;
}
