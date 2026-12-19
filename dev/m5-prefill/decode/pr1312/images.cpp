#include "TestMetalMemory.hpp"
#include "EngineHarness.hpp"
#include <iostream>
using namespace splash;
using namespace splash::engine;
int main() {
  test::HarnessOptions options{.pages = 256, .memory = test::FakeMemory::Config{}};
  options.engine.prefillCheckpointTokens = 0;
  options.engine.maxImagePatches = 256;
  test::EngineHarness h(std::move(options));
  std::vector<uint32_t> x(16, 1000);
  x.insert(x.end(),
           {10, 10, 10, 10, 12, 10, 10, 10, 10, 12, 10, 10, 10, 10, 12, 10, 10, 10, 10, 13, 4, 34, 35});
  ImageSpan image{16, 16, 8, 8, 1, 2};
  auto req = h.request(1, x);
  req.images = {image};
  req.imagePixels.resize(image.pixelBytes(ops::kImagePatchPixels));
  req.generationPromptTokens = 2;
  h.engine.submit(std::move(req));
  h.runUntilIdle();
  auto second = h.request(2, x);
  second.images = {image};
  second.images[0].pixelsOmitted = true;
  second.generationPromptTokens = 2;
  h.engine.submit(std::move(second));
  h.runUntilIdle();
  std::cout << "start " << h.events.starts.back() << " restored " << h.model.lastRestoredTokens
            << " engine end " << image.end() << " Pixtral end " << image.end() + image.gridHeight / 2
            << " pixel requests " << h.events.pixelRequests.size() << " held "
            << h.model.lastImagePixels.size() << std::endl;
}
