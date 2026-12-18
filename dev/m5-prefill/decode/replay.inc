// Diagnostic build only. Include inside gpuStep before profile.report(rows).
// Replay a whole family with the resident matrices, never one hot matrix.
// The last layer supplies the same activation and valid route IDs to each
// layer. Writes clobber transient buffers, so exit after the measurement.
if (rows == 1 && predict && std::getenv("NANO_REPLAY")) {
  for (auto family : {"bf16", "head", "mxfp8", "w1", "w2", "index", "select", "attention",
                      "nano_read_norm", "nano_read_pair", "nano_conv", "nano_gdp_prepare",
                      "nano_gdp", "nano_norm", "nano_route", "nano_write", "nano_latent", "nano_sum", "nano_sum_norm_f32",
                      "nano_activation", "nano_index_input", "nano_index_prepare", "nano_argmax"}) {
    std::vector<metal::ComputeDispatch> group;
    uint64_t bytes = 0;
    for (auto d : work) {
      auto &name = d.pipelineName;
      const uint32_t n = d.threadgroups.x * 8;
      std::string_view kind = name;
      uint64_t size = 0;
      if (name == "nano_gemv_bf16" || name == "nano_gemv_mxfp8" || name == "nano_adaptive_dense") {
        const auto k = *static_cast<const uint32_t *>(d.bytes[0].data);
        const bool fp8 = name == "nano_gemv_mxfp8";
        kind = fp8 ? "mxfp8" : n == vocab ? "head" : "bf16";
        size = uint64_t(n) * k / 32 * (fp8 ? 33 : name == "nano_adaptive_dense" ? 32 : 64);
      } else if (name == "nano_bank") {
        kind = n == 1024 ? "w1" : "w2";
        size = 10 * 4096 * 768 / 32 * 17;
      } else if (name == "nano_index_scores" || name == "nano_index_decode") {
        kind = "index";
        size = uint64_t(stepIndex) * 256;
      } else if (name == "nano_select" || name == "nano_digit" || name == "nano_cut" ||
                 name == "nano_count" || name == "nano_scatter") {
        kind = "select";
      } else if (name == "nano_attention" || name == "nano_scores") kind = "attention";
      if (kind != family) continue;
      bytes += size;
      group.push_back(d);
    }
    if (group.empty()) continue;
    if (std::getenv("NANO_ROTATE")) {
      const std::string_view kindOf(family);
      std::vector<metal::ComputeDispatch> shapes;
      for (const auto &d : group) {
        const auto n = d.threadgroups.x * 8;
        if ((kindOf == "bf16" && n == 3072) || (kindOf == "mxfp8" && n == 4096) ||
            kindOf == "w1" || kindOf == "w2") shapes.push_back(d);
      }
      if (shapes.empty()) continue;
      const uint32_t k = *static_cast<const uint32_t *>(shapes.front().bytes[0].data);
      std::erase_if(shapes, [&](const auto &d) { return *static_cast<const uint32_t *>(d.bytes[0].data) != k; });
      const uint64_t chunk = kindOf == "w1" || kindOf == "w2" ? 10 * 4096 * 768 / 32 * 17 :
          shapes.front().threadgroups.x * 8 * k / 32 * (kindOf == "bf16" ? 64 : 33);
      std::vector<metal::ComputeDispatch> hot(shapes.size(), shapes.front());
      for (int i = 0; i < 24; ++i) {
        const int same = (i ^ (i >> 1)) & 1;
        const double seconds = gpu.submitCommandAsync(same ? hot : shapes).wait().gpuSeconds;
        std::fprintf(stderr, "rotation %s %u %zu %llu %d %.6f\n", family, k, shapes.size(), chunk, same, seconds * 1e3);
      }
      continue;
    }
    for (int i = 0; i < 13; ++i) {
      const auto seconds = gpu.submitCommandAsync(group).wait().gpuSeconds;
      std::fprintf(stderr, "replay %s %zu %llu %.6f\n", family, group.size(), bytes, seconds * 1e3);
    }
  }
  std::exit(0);
}
