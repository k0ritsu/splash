# NemoChonk Nano Preview on M5 Max

Measurements use the original four safetensors shards on a 128 GiB Mac,
one greedy sequence, and the 2048-token limit. Each launch starts a fresh
process and an empty expert cache. The filesystem cache was left alone.
Timings exclude the launcher and tokenizer. The first token includes model
setup and the six prompt tokens. Decode measures the next 32 steps.

```sh
make -j8
MODEL="$HOME/Documents/Strata/Models/NemoChonk-Nano"
echo '1 2599 9056 1398 10188 1460' | SPLASH_NANO_PROFILE=1 \
  build/splash generate-native "$MODEL" 33 2 > /tmp/nano.ids 2> /tmp/nano.log
echo '1 1000 1234' | build/splash generate-native "$MODEL" 1 2 --trace > /tmp/nano.f32
shasum -a 256 /tmp/nano.ids /tmp/nano.f32
```

Omit the profile variable for timing alone. Each profile line describes one
input token. Skip the first six lines when averaging decode. Tracing also
computes the vocabulary projection on every prompt position, so keep it
separate from timing.

## Iterations

Each intermediate row is one profiled run. The baseline and the last row
use the normal executable without profiling. The final row gives medians of
three runs with decode times 1.853, 1.856 and 2.005 s. Metal allocations
ended at 17.07 GiB in both versions. Two additional baseline runs during
CPU regression testing took 9.742 and 9.616 s to decode the same IDs. The
4.30x comparison uses the fastest baseline run, taken before those tests,
and the median final run. The two CLI examples in the model guide were
also timed during CPU tests.

| Change | First token, s | Decode, s | Tokens/s | Waits per step |
| --- | ---: | ---: | ---: | ---: |
| 6f74f209 initial implementation | 5.325 | 7.983 | 4.01 | 965 |
| 0131af41 profiling enabled | 5.251 | 7.878 | 4.06 | 965 |
| b22d2cc0 group ten experts per projection | 4.946 | 6.110 | 5.24 | 461 |
| 6c9c0831 group mixer and router inputs | 5.191 | 5.998 | 5.34 | 257 |
| adbabec5 Metal activation and rounding | 4.712 | 4.529 | 7.07 | 197 |
| 82fca420 single-row Metal GEMV | 4.539 | 4.367 | 7.33 | 197 |
| c1750323 parallel expert reads | 3.799 | 2.677 | 11.95 | 197 |
| 8d4fd6ce E4M3 spacing from exponent | 2.049 | 2.704 | 11.83 | 197 |
| d0743a54 vectorize recurrent state across values | 2.043 | 2.536 | 12.62 | 197 |
| 51be44e8 combine shared FFN and routed output | 1.975 | 2.446 | 13.08 | 169 |
| dd0f3f7a issue shortcut alongside mixer inputs | 1.939 | 2.289 | 13.98 | 141 |
| 4182880c overlap reads with mixer | 1.870 | 2.048 | 15.63 | 141 |
| db797007 consume original MXFP4 planes | 1.761 | 1.854 | 17.26 | 141 |
| 7dc91a07 parallelize MXFP8 weight preparation | 1.599 | 1.901 | 16.83 | 141 |
| Final, profiling disabled | 1.437 | 1.856 | 17.24 | 141 |

Single runs vary with I/O and GPU contention. The first grouped mixer run
took 9.343 s for decode with 176 ms/step in loading. The repeat in the table
spent 68 ms/step loading the same weights. The two MXFP8 preparation changes
target startup. Their small decode fluctuations do not establish a speedup.

## Where the time went

Average milliseconds over 32 decode steps, using the instrumented builds.

| Counter | Initial | Final |
| --- | ---: | ---: |
| Whole step | 246.16 | 59.28 |
| Weight preparation and exposed read waits | 65.40 | 10.10 |
| Metal submission through completion | 160.70 | 43.75 |
| GPU time inside submissions | 27.37 | 22.97 |
| Vocabulary projection inside GPU time | 2.87 | 2.79 |
| Host quantization and input conversion | 4.98 | 0.19 |
| GDP recurrence and gate | 7.44 | 2.34 |
| Attention core | 0.32 | 0.31 |

The difference between submission and GPU time includes encoding, scheduling
and host wakeup. Each step still has 141 command boundaries and 1025
dispatches. The GPU now runs the clamped squared ReLU and block rounding
between projections. Previously the host spent another 3.57 ms per step
on activation alone. The expert GPU counter now includes that activation.
The largest BF16 matrix reads 1.5 GiB per step. Its isolated timings were
2.746 ms with the general projection and 2.749 ms with the specialized
kernel, consistent with a bandwidth limit. Both MXFP4 expert shapes were
about 1.35 times faster in isolation with the specialized kernel before
the change in packing.

Of 52.40 GiB of text projections, 44.625 GiB belong to routed experts.
The run brought in an average of 184.68 MiB of new matrices per decode
step. The loader allocates shared Metal buffers for selected experts only.
Ten SSD readers fill the code and exponent planes directly. The host can
compute the mixer during those reads. The load counter includes scheduling
and the remaining wait. It excludes time hidden by the mixer. Full preload
would read tens of GiB that these prompts never use.

## Numerical checks and rejected experiments

For every accepted iteration the full three-position FP32 trace and all
33 generated IDs matched the baseline byte for byte. The trace contains
all 72 residual outputs, final normalization and all 262144 logits per
position. Local baseline SHA-256 values for the commands above are

```
87c949395acf9abcbfcf16e610c36420a99b151650a95107b10d509c2e39dea1  /tmp/nano.ids
3e0d30a5c5a266afc4822d2ae8a57ac42c6f9efe07c476a25634bd85d1d2fa13  /tmp/nano.f32
```

The six-position English and 24-position Russian traces also matched the
original executable byte for byte in the final build. Against the independent
[CPU reference](models.md#nemochonk-nano-preview), greedy IDs matched
3/3, 6/6 and 23/24 respectively. Minimum logit cosines were 0.99623,
0.99312 and 0.93358. The existing Russian near-tie remains. The comparison
does not exercise the upstream CUDA runtime.

* A first transposed GDP implementation allowed contraction in the dot
  product. It took 1.98 ms in the GDP core but changed 779715 trace values
  while preserving generated IDs. Disabling contraction locally restored exact
  agreement at 2.20 ms. State updates retain their original arithmetic.
* An intermediate Metal library built while testing GEMV tile sizes produced
  non-finite logits. That run was discarded. Rebuilding the matching
  eight-row shader and host dispatch restored exact agreement.
