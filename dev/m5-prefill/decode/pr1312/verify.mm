// PR-only diagnostics. Neither Q8 nor SSD streaming is enabled.
#define main unused_suite_main
#include "hybrid_text_metal_test.mm"
#undef main
#include <fstream>
#include <iostream>

int main(int argc, char **argv) {
  if (argc != 4)
    return 2;
  using splash::model::NemoChonk;
  using Item = NemoChonk::LaneSubmit;
  using Phase = NemoChonk::Phase;
  MetalBackend gpu(argv[1]);
  pagedAttention(gpu);
  groupedExperts(gpu);
  projectionsAndArgmax(gpu);
  multiRequestKernels(gpu);
  attentionSplitBoundaryParity(gpu);
  std::cout << "synthetic tests passed" << std::endl;
  NemoChonk net(gpu, argv[2], 256, 64, 0, 2, false);
  std::ifstream in(argv[3]);
  std::vector<uint32_t> ids(64);
  for (auto &id : ids)
    if (!(in >> id))
      return 3;
  const uint32_t first[] = {0}, second[] = {1};
  auto step = [&](uint32_t token) {
    Item item{0, {&token, 1}, true, first};
    (void)net.submitBatch({&item, 1}, {}, Phase::Decode).wait();
    net.finishStep();
    auto v = net.verifiedLogits(0);
    return std::vector<float>(v.begin(), v.end());
  };
  auto prefix = [&] {
    net.reset(true);
    Item item{0, {ids.data(), 16}, true, first};
    (void)net.submitBatch({&item, 1}, {}, Phase::Prefill).wait();
    net.finishStep();
  };
  auto compare = [](auto &a, auto &b) {
    float peak = 0;
    int different = 0;
    for (size_t j = 0; j < a.size(); ++j) {
      if (!std::isfinite(a[j]) || !std::isfinite(b[j]))
        throw std::runtime_error("nonfinite");
      peak = std::max(peak, std::abs(a[j] - b[j]));
      different += a[j] != b[j];
    }
    std::cout << " different " << different << " max " << peak << " top "
              << std::max_element(a.begin(), a.end()) - a.begin() << ' '
              << std::max_element(b.begin(), b.end()) - b.begin() << std::endl;
  };
  prefix();
  std::vector<uint8_t> state(net.stateSnapshotBytes());
  net.captureState(0, state);
  for (unsigned accepted = 0; accepted <= 3; ++accepted) {
    net.restoreState(0, 16, state, true);
    net.reset(false, 1);
    Item batch[] = {{0, {ids.data() + 16, 1}, true, first, 3}, {1, {ids.data() + 40, 4}, false, second}};
    (void)net.submitBatch(batch, {}, Phase::Prefill).wait();
    std::vector<uint32_t> draft;
    for (unsigned i = 0; i < 3; ++i)
      draft.push_back(net.proposal(i));
    net.commit(accepted);
    net.finishStep(1);
    if (net.length() != 17 + accepted || net.length(1) != 4)
      return 4;
    auto verified = step(ids[21]);
    prefix();
    step(ids[16]);
    for (unsigned j = 0; j < accepted; ++j)
      step(draft[j]);
    auto replay = step(ids[21]);
    std::cout << "accepted " << accepted;
    compare(verified, replay);
    for (unsigned extra : {4, 0, 5}) {
      net.restoreState(0, 16, state, true);
      net.reset(false, 1);
      uint32_t rows[] = {ids[16], draft[0], draft[1], draft[2]};
      if (extra == 5)
        for (unsigned j = accepted + 1; j < 4; ++j)
          rows[j] = ids[27 + j];
      Item control[] = {{0, rows, true, first, 0, {}, 3},
                        {1, {ids.data() + (extra == 5 ? 46 : 40), 4}, false, second}};
      (void)net.submitBatch({control, extra ? 2u : 1u}, {}, extra ? Phase::Prefill : Phase::Decode).wait();
      net.commit(accepted);
      if (extra)
        net.finishStep(1);
      auto external = step(ids[21]);
      std::cout << "accepted " << accepted << " vs external "
                << (extra == 5 ? "8 modified"
                    : extra    ? "8 identical"
                               : "4 alone");
      compare(verified, external);
    }
  }
  prefix();
  auto before = step(ids[16]);
  net.clearPage(0); // Simulate missing KV, not a lifecycle test of release().
  net.restoreState(0, 16, state, true);
  auto after = step(ids[16]);
  std::cout << "missing page";
  compare(before, after);
}
