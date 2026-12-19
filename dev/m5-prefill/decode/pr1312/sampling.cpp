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
  using namespace splash;
  std::vector<uint32_t> prefix{1001, 1001, 1001, 1001, 1001, 1001, 1000, 1000, 1001, 1001, 1001, 1001, 1001};
  ModelRequest req{.prompt = prefix, .maxNewTokens = 16};
  req.sampling.temperature = 1;
  req.sampling.seed = 18;
  Sequence sequence(req);
  sequence.limit = 16;
  sequence.lookup.append(prefix);
  ModelStepResult step;
  std::fill(logits.begin(), logits.end(), -100.f);
  logits[1000] = logits[1001] = 0;
  sequence.accept(sequence.sample(logits).value(), step);
  auto props = sequence.lookup.proposals(7);
  if (props.size() < 2)
    return 1;
  auto t = sequence.verifyLookupSampled(logits, props[0], {});
  if (t.accepted)
    return 2;
  sequence.pendingToken = t.token;
  sequence.pendingToken.reset(); // resume() discards the residual sample
  std::cout << "lookup " << props[0] << " pending " << t.token.value() << " after resampling "
            << sequence.sample(logits).value() << '\n';
  std::vector<uint32_t> think{1000, 34};
  ThinkingBudget budget{8, {35}, 35};
  ModelRequest strict{
      .prompt = think, .maxNewTokens = 16, .flags = RequestStrictThinking, .thinkingBudget = &budget};
  Sequence x(strict);
  logits[2] = 1;
  logits[1000] = 0;
  logits[1001] = -1;
  std::cout << "strict EOS allowed on GPU? " << bool(x.allowMask() & TEXT_ALLOW_END) << " CPU selected "
            << *x.sample(logits) << " expected 1000" << std::endl;
  strict.flags = 0;
  strict.constraint = ConstraintMode::TokenMask;
  Sequence y(strict);
  y.generated = 8;
  y.mask.assign(8192, 0);
  y.mask[1000 / 32] |= 1u << (1000 % 32);
  std::cout << "constraint selected " << y.sample(logits).value_or(UINT32_MAX) << " expected 1000"
            << std::endl;
}
