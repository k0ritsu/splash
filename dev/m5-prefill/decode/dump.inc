    if (const char *dump = std::getenv("NANO_DUMP")) {
      FILE *file = std::fopen(dump, "ab");
      if (!file) throw std::runtime_error("opening score dump");
      for (uint32_t r = start; r < rows; ++r) {
        const uint32_t n = first + r + 1;
        std::fwrite(&n, 4, 1, file);
        std::fwrite(scores + size_t(r) * cacheRows, 4, n, file);
        std::fwrite(ids + r * topK, 4, topK, file);
      }
      if (std::fclose(file)) throw std::runtime_error("writing score dump");
    }
