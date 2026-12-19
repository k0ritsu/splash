// CPU-only probe for the private sequence implementation at PR 1312, 41b9563a.
#include "model/ResidentDecoder.cpp"
#include <iostream>

int main() {
  using Sequence = splash::model::ResidentDecoder::Sequence;
  const uint32_t prompt[] = {1, 1000};
  splash::ModelRequest request{};
  request.prompt = prompt;
  request.flags = splash::RequestIgnoreEndOfSequence;
  request.sampling.repetitionPenalty = 2;
  Sequence greedy(request);
  greedy.limit = 8;
  std::vector<float> logits(262144, -100.f);
  logits[1000] = 4;
  logits[1001] = 3;
  std::cout << "prompt penalty: expected 1001, actual " << greedy.sample(logits).value()
            << ", predicts=" << greedy.predicts() << '\n';
  request.sampling = {};
  request.sampling.temperature = 1;
  Sequence sampled(request);
  std::fill(logits.begin(), logits.end(), -19.f);
  logits[1000] = 0;
  auto dist = sampled.targetDistribution(logits);
  double tail = 261143 * std::exp(-19.);
  std::cout << "minP=0: candidates=" << dist.size() << ", excluded probability=" << tail / (1 + tail) << '\n';
}
