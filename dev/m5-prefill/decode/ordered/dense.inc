if (rows == 512 && std::getenv("NANO_DENSE_PAIR")) {
  unsigned tested = 0;
  for (const auto &d : work) {
    if (d.pipelineName != "nano_tensor_mxfp8")
      continue;
    const auto *dim = static_cast<const uint32_t *>(d.bytes[0].data);
    const uint32_t n = dim[1], k = dim[2];
    if (n * k != 12288 * 3072)
      continue;
    ++tested;
    Graph band;
    band.add("nano_expand_mxfp8", {d.buffers[1].buffer, expertOutput}, n * k, {n * k / 2048, 1, 1}, {128, 1, 1});
    band.add("nano_tensor_bf16", {d.buffers[0].buffer, expertOutput, d.buffers[2].buffer},
             std::array<uint32_t, 4>{rows, n, k, 0}, {n / 64, rows / 128, 1}, {128, 1, 1});
    gpu.preparePipelines(band.dispatches());
    std::vector<float> ref(rows * n);
    const auto y = static_cast<const float *>(d.buffers[2].buffer.contents());
    for (unsigned j = 0; j < 12; ++j) {
      const bool expanded = (j ^ (j >> 1)) & 1;
      const auto ms = gpu.submitCommandAsync(expanded ? band.dispatches() : std::span{&d, 1}).wait().gpuSeconds * 1000;
      if (j == 0)
        for (unsigned r = 0; r < rows; ++r)
          std::copy_n(y + r * layout::projection, n, ref.data() + r * n);
      if (j == 1)
        for (unsigned r = 0; r < rows; ++r)
          if (std::memcmp(y + r * layout::projection, ref.data() + r * n, n * 4))
            throw std::runtime_error("dense mismatch");
      std::fprintf(stderr, "dense,%u,%u,%u,%d,%.7f\n", n, k, j, expanded, ms);
    }
  }
  if (!tested)
    throw std::runtime_error("dense comparison requires the pre-expansion build");
  std::exit(0);
}
