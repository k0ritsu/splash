  // Included inside Nano. Only the key cache survives the attention layer.
  struct IndexBuffers {
    Buffer q, k, weights;
  };
  Buffer indexQueries, indexWeights;

  IndexBuffers gpuIndexer(const std::string &p, uint32_t maxTokens) {
    static_assert(width == 3072 && layout::activation >= 2 * width);
    const auto prefix = p + "indexer.";
    if (!indexQueries) {
      indexQueries = storage(capacity * 512 / 2, "index queries");
      indexWeights = storage(capacity * 4, "index head weights");
    }
    auto keys = gpu.allocateBuffer(uint64_t{maxTokens} * 128 * sizeof(uint16_t), metal::BufferStorage::Shared,
                                   prefix + "keys");

    // Both BF16 projections consume gpuRead(..., false) before Q's LayerNorm.
    // The four-output Adaptive kernel fits weights_proj exactly. The regular
    // GEMV would read eight rows from a four-row checkpoint tensor.
    gpuProject(width, prefix + "wk", 128, Mode::BF16, 512);
    ops::addNanoAdaptiveDense(decode, input, matrix(prefix + "weights_proj", 4, width, Mode::BF16),
                              projectionRows(640, 4), 4, width);
    decode.add("nano_index_input", {input, constant(prefix + "q_input_norm.weight", width),
                                    constant(prefix + "q_input_norm.bias", width)}, {1, 1, 1});
    gpuProject(width, prefix + "wq_b", 512, Mode::MXFP8);
    decode.add("nano_index_prepare", {output, constant(prefix + "k_norm.weight", 128),
                                      constant(prefix + "k_norm.bias", 128), position,
                                      indexQueries, keys, indexWeights, input}, {5, 1, 1}, {32, 1, 1});
    return {indexQueries, keys, indexWeights};
  }
