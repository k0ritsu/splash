#include "TestMetalMemory.hpp"
#include "EngineHarness.hpp"
#include <iostream>
using namespace splash;
using namespace splash::engine;
int main() {
  test::Weights weights;
  test::HarnessOptions options{.pages = 256, .memory = test::FakeMemory::Config{}};
  options.engine.prefillCheckpointTokens = 0;
  options.engine.weights = WeightResidencyConfig{
      .weights = &weights,
      .admit = [](uint64_t, const std::function<void()> &allocate) -> metal::AllocationResult {
        allocate();
        return {};
      }};
  test::EngineHarness h(std::move(options));
  std::vector<uint32_t> x(1025, 5);
  h.engine.submit(h.request(1, x));
  h.runUntilIdle();
  std::cout << "before " << h.cache.probe(x, {}).cachedTokens() << " release "
            << h.engine.releaseWeights(h.now()) << " after " << h.cache.probe(x, {}).cachedTokens()
            << std::endl;
  x.push_back(6);
  h.engine.submit(h.request(2, x));
  for (int i = 0; i < 20000 && !test::idle(h.engine); ++i) {
    if (!h.engine.commandInFlight()) {
      h.engine.collectLandings(h.now());
      (void)h.governor->controlPass(h.now());
    }
    (void)h.tick();
    h.advanceTo(h.now() + 1.0);
    h.model.restoreControl->ready = true;
  }
  std::cout << "restores " << weights.restores << " starts " << h.events.starts.size() << " reused "
            << h.events.starts.back() << std::endl;
}
