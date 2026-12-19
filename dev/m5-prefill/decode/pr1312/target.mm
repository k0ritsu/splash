// Teacher-forced baseline. The reverse pass also tests commit outside the timing loop.
#include <CommonCrypto/CommonDigest.h>
#import <Foundation/Foundation.h>
#include "metal/BackendInstrumentation.hpp"
#ifdef UPSTREAM
#include "model/NemoChonk.hpp"
#else
#include "model/NemoChonk.mm"
#endif
#include <chrono>
#include <fstream>
#include <numeric>
#include <iostream>

using namespace splash;
using Probe = metal::BackendInstrumentation;
using Clock = std::chrono::steady_clock;
static double elapsed(Clock::time_point t) {
  return std::chrono::duration<double, std::milli>(Clock::now() - t).count();
}
#ifdef UPSTREAM
using Id = uint32_t;
#else
using Id = int;
#endif

int main(int argc, char **argv) {
  @autoreleasepool {
    if (argc != 5)
      return 2;
    std::string root = argv[3], dest = root + "/" + argv[4];
    auto ids = [&](std::string name) {
      std::ifstream in(root + "/" + name + ".ids");
      std::vector<Id> v;
      for (int id; in >> id;)
        v.push_back(id);
      if (v.size() < 129)
        throw std::runtime_error("short input");
      return v;
    };
    auto code = ids("code");
    constexpr unsigned context = 32864, chunk = 2048;
    if (code.size() <= context)
      return 3;
    auto start = Clock::now();
#ifdef UPSTREAM
    metal::MetalBackend gpu(argv[2]);
    model::NemoChonk net(gpu, argv[1], context, chunk, 0, 1, false, {});
    std::vector<uint32_t> pages(net.poolPages());
    std::iota(pages.begin(), pages.end(), 0);
    auto reset = [&] { net.reset(false); };
#else
    setenv("SPLASH_NANO_RESIDENT", "1", 1);
    setenv("SPLASH_NANO_FAST", "1", 1);
    unsetenv("SPLASH_NANO_ADAPTIVE");
    unsetenv("SPLASH_NANO_PROFILE");
    unsetenv("SPLASH_NANO_WINDOW");
    model::checkConfig(argv[1]);
    model::Nano net(argv[1], argv[2], chunk, context);
    net.prepareResident(false);
    if (const char *manifest = std::getenv("CHECK_PACKED")) {
      std::ifstream in(manifest);
      std::string line;
      std::getline(in, line);
      unsigned count = 0;
      while (std::getline(in, line)) {
        auto comma = line.find(',');
        auto key = line.substr(0, comma);
        auto n = std::stoul(line.substr(comma + 1));
        auto &buf = net.matrices.at(key);
        if (buf.sizeBytes() < n + n / 32)
          throw std::runtime_error(key);
        uint8_t digest[CC_SHA256_DIGEST_LENGTH];
        CC_SHA256(buf.contents(), n + n / 32, digest);
        for (auto v : digest)
          printf("%02x", v);
        printf(" %s\n", key.c_str());
        ++count;
      }
      return count == 104 ? 0 : 1;
    }
    auto &gpu = net.gpu;
    auto reset = [&] {
      net.finishGeneration();
      net.stepIndex = 0;
      unsigned cleared = 0;
      for (const auto &d : net.decode.dispatches()) {
        if (d.pipelineName != "nano_conv" && d.pipelineName != "nano_gdp")
          continue;
        auto b = d.buffers[d.pipelineName == "nano_conv" ? 1 : 2].buffer;
        memset(b.contents(), 0, b.sizeBytes());
        ++cleared;
      }
      if (cleared != 64)
        throw std::runtime_error("unexpected state count");
    };
#endif
    std::ofstream log(dest + ".csv");
    log << "stage,length,round,index,ms,id,allocated_bytes\n";
    auto record = [&](const char *name, int n, int r, int i, double ms, int id) {
      log << name << ',' << n << ',' << r << ',' << i << ',' << std::fixed << ms << ',' << id << ','
          << gpu.memoryStats().allocatedBytes << '\n';
    };
    record("setup", 0, 0, 0, elapsed(start), -1);
    std::cerr << "loaded " << elapsed(start) << " ms\n";
    auto run = [&](std::span<const Id> tokens, bool last, bool decode, std::ofstream *dump = nullptr) -> int {
#ifdef UPSTREAM
      model::NemoLaneSubmit item{0, tokens, last, pages};
      if (!dump)
        item.options.allowMask = TEXT_ALLOW_ALL;
      using Phase = model::NemoChonk::Phase;
      (void)net.submitBatch({&item, 1}, {}, decode ? Phase::Decode : Phase::Prefill).wait();
      net.finishStep(0, false);
      if (!last)
        return -1;
      if (!dump)
        return net.verifiedArgmax(0);
      auto logits = net.verifiedLogits(0);
#else
      (void)decode;
      int winner = net.gpuStep(tokens, last, {});
      if (!dump)
        return winner;
      std::span<const float> logits(static_cast<const float *>(net.output.contents()), 262144);
#endif
      dump->write(reinterpret_cast<const char *>(logits.data()), logits.size_bytes());
      if (!*dump)
        throw std::runtime_error("logit write failed");
      return std::max_element(logits.begin(), logits.end()) - logits.begin();
    };
    auto prefill = [&](unsigned n, unsigned size, std::ofstream *dump = nullptr) {
      int id = -1;
      for (unsigned i = 0; i < n; i += size) {
        bool last = i + size >= n;
        id = run({code.data() + i, std::min(n - i, size)}, last, false, last ? dump : nullptr);
      }
      return id;
    };
    auto measure = [&](unsigned n, int round, unsigned steps) {
      reset();
      auto before = Clock::now();
      int first = prefill(n, chunk);
      record("prefill", n, round, 0, elapsed(before), first);
      std::vector<double> times(steps);
      std::vector<int> predictions(steps);
      for (unsigned i = 0; i < steps; ++i) {
        auto t = Clock::now();
        predictions[i] = run({code.data() + n + i, 1}, true, true);
        times[i] = elapsed(t);
      }
      for (unsigned i = 0; i < steps; ++i)
        record("decode", n, round, i, times[i], predictions[i]);
      log.flush();
      std::cerr << n << " " << round << " " << std::accumulate(times.begin(), times.end(), 0.) / steps
                << " ms\n";
    };
    measure(2048, 0, 8);
    if (std::getenv("REVERSE")) {
      measure(2048, 1, 64);
      measure(8192, 1, 64);
      Probe::captureCommands(gpu, true);
      run({code.data() + 8256, 1}, true, true);
      auto commands = Probe::takeCapturedCommands(gpu);
      Probe::captureCommands(gpu, false);
      std::ofstream out(dest + ".rotation");
      // Replay changes scratch buffers. The final layer supplies routing and inputs.
      for (int w : {1, 2}) {
        std::vector<metal::ComputeDispatch> group;
        for (auto &cmd : commands)
          for (auto &dispatch : cmd.dispatches) {
            auto &name = dispatch.pipelineName;
            if ((name == "nano_bank" && (dispatch.threadgroups.x == 128 ? 1 : 2) == w) ||
                name == (w == 1 ? "latent_expand" : "latent_contract"))
              group.push_back(dispatch);
          }
        if (group.size() != 28)
          throw std::runtime_error("unexpected expert count");
        std::vector<metal::ComputeDispatch> hot(28, group.front());
        for (int i = 0; i < 24; ++i) {
          bool same = (i ^ (i >> 1)) & 1;
          double ms = gpu.submitCommandAsync(same ? hot : group).wait().gpuSeconds * 1000;
          out << w << ',' << i << ',' << same << ',' << ms << '\n';
        }
      }
#ifdef UPSTREAM
      reset();
      prefill(32, chunk);
      std::vector<uint8_t> snapshot(net.stateSnapshotBytes());
      net.captureState(0, snapshot);
      for (int trial = 0; trial < 4; ++trial) {
        if (trial == 3) {
          reset();
          prefill(32, chunk);
        } else
          net.restoreState(0, 32, snapshot, false);
        if (trial < 2) {
          Id rows[] = {code[32], code[33], code[34 + trial], code[35 + trial]};
          model::NemoLaneSubmit item{0, rows, true, pages, 0, {}, 3};
          (void)net.submitBatch({&item, 1}, {}, model::NemoChonk::Phase::Decode).wait();
          net.commit(1);
        } else {
          for (int i : {32, 33})
            run({code.data() + i, 1}, true, true);
        }
        std::ofstream dump(dest + ".resume" + std::to_string(trial), std::ios::binary);
        run({code.data() + 34, 1}, true, true, &dump);
      }
#endif
      return 0;
    }
    for (int r = 1; r <= 3; ++r) {
      measure(2048, r, 64);
      measure(8192, r, 64);
    }
    measure(32768, 1, 64);
    for (std::string name : {"code", "docs", "tools", "prose_en"}) {
      auto input = ids(name);
      std::ofstream dump(dest + "." + name, std::ios::binary);
      reset();
      for (int i = 0; i < 128; ++i)
        run({input.data() + i, 1}, true, true, &dump);
    }
    for (unsigned size : {2048, 512}) {
      reset();
      std::ofstream dump(dest + ".tail" + std::to_string(size), std::ios::binary);
      prefill(2048, size, &dump);
      for (int i = 0; i < 64; i++)
        run({code.data() + 2048 + i, 1}, true, true, &dump);
    }
    reset();
    std::ofstream profile(dest + ".gpu");
    auto collect = [&](const char *stage, int i) {
      for (const auto &t : Probe::takeDispatchProfile(gpu))
        profile << stage << ',' << i << ',' << t.pipelineName << ',' << t.gpuSeconds * 1e6 << '\n';
    };
    Probe::setDispatchProfiling(gpu, true);
    prefill(2048, chunk);
    collect("prefill", 0);
    for (int i = 0; i < 4; i++) {
      run({code.data() + 2048 + i, 1}, true, true);
      collect("decode", i);
    }
    Probe::setDispatchProfiling(gpu, false);
  }
}
