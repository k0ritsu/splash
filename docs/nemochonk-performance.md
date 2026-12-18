# NemoChonk Nano Preview on M5 Max

For ordered reductions, MXFP4/MXFP8 unpacking and the 256K time breakdown, see the [Fast follow-up](../dev/m5-prefill/decode/ordered/README.md).

For single-sequence Fast decode, measured bandwidth, DSA profiling and probability checks, see the [M5 Max decode study](../dev/m5-prefill/decode/README.md).

For chunked DSA through 1M tokens see the [long-context results](../dev/m5-prefill/long/README.md).
For the earlier layer-wise resident implementation, see the
[Code (Python) benchmark, numerical checks and profiling results](../dev/m5-prefill/resident/README.md).
The eight-row measurements below describe the previous implementation.

The original streaming measurements use four safetensors shards on a 128 GiB Mac,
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

Omit the profile variable for timing alone. Each streaming profile line describes
one input token. Skip the first six lines when averaging decode. Tracing also
computes the vocabulary projection on every prompt position, so keep it
separate from timing.

## Resident batch prefill and shared attention, 18 December 2026

These measurements compare the sequential build at `5f810d8d` with
`46204a3b` on the same 128 GiB M5 Max and four local shards. Each cell
comes from one fresh profiled process. The prompt starts with BOS, then
repeats `2599 9056 1398 10188 1460` to the requested length. Setup includes
loading weights and preparing both graphs. Prefill ends at the first greedy
ID, including the final vocabulary projection. Decode covers the following
32 tokens with EOS set to 262143. The context limit remains 2048.

| Prompt | Setup s, new | Prefill s, old → new | Prefill tok/s, old → new | Speedup | Decode tok/s, old → new | GPU ms/decode, old → new |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 6 | 4.435 | 0.132 → 0.045 | 45.52 → 134.30 | 2.95× | 46.24 → 45.13 | 20.83 → 21.43 |
| 128 | 4.338 | 2.459 → 0.482 | 52.06 → 265.48 | 5.10× | 45.78 → 45.85 | 21.17 → 21.03 |
| 512 | 4.375 | 10.056 → 1.896 | 50.91 → 269.99 | 5.30× | 42.50 → 46.18 | 22.78 → 20.99 |
| 2015 | 4.356 | 44.753 → 8.603 | 45.03 → 234.21 | 5.20× | 34.48 → 38.23 | 28.15 → 25.40 |

The short decode difference did not persist across three paired repeats.
The 32-step times were 0.690, 0.685 and 0.685 s before and 0.685, 0.700
and 0.685 s after. Both medians were 46.72 tok/s. The corresponding
prefill medians were 0.1264 and 0.0443 s.

A paired repeat at 2015 tokens measured 48.470 vs 8.140 s for prefill
and 32.06 vs 38.37 tok/s for decode. All 33 generated IDs matched in
each pair, including at the context limit. Absolute rates varied between
runs, so the table reports the original sweep without substituting faster
repeats.

Metal allocations rose from 53.06 to 53.08 GiB for ordinary resident
generation. A trace uses 53.10 GiB. Most of the time to the first token
on short requests is still spent loading weights. The default streaming
route is unchanged.

### Changes and experiments

* **Attention.** One 256-thread group handles a head. Its first SIMD
  group computes the maximum and probabilities for each 64-key tile.
  All channels share these weights and a single ordered FP32 denominator.
  The numerator still rounds weights to BF16 and rescales at the same
  tile boundaries. After 512 prompt tokens, decode improved from 42.50
  to 46.04 tok/s with this change alone. A discarded variant shared
  probabilities across only 32 channels using SIMD broadcasts. It
  reached 43.96 tok/s and still repeated work eight times per head.
* **RMS.** Staging the mixed residual directly in threadgroup memory
  eliminates 101 separate residual-read dispatches and their writes
  to scratch per full graph. The sum retains its original left-to-right FMA order.
  After a six-token prompt, 32 decode steps took 0.686 s before fusion
  and 0.681 s after it. The timing difference is small.
* **MXFP4.** W1 assigns four independent output tiles per threadgroup,
  accumulating alternating one- and two-step splits locally. W2 unrolls
  four 64-input steps at a time. Isolated warm synthetic measurements
  fell from 51.45 to 46.83 µs for W1 and 47.59 to 45.73 µs for W2.
  These timings do not predict the full graph speedup. Short decode
  took 0.685 s after this change.
* **BF16 and MXFP8.** Each 8×8 MMA now consumes eight prompt rows
  instead of replicating one. The two FP32 accumulation chains and
  eight ordered splits are unchanged. Each packed MXFP8 block is
  expanded once for all eight rows. The last partial tile has padded
  activations. Only live rows enter state updates. Single-row tails and
  decode use GEMV. Convolution and GDP advance sequentially inside
  their kernels. KV writes run together, with scores and softmax bounded
  by each row's absolute position.
* **Expert reuse.** The latent kernel records one four-bit slot per
  prompt row for each expert. The first occurrence runs W1 and W2
  for every row that selected it. Results go back to the original
  top-ten slots before the ordered weighted sum. At 512 tokens, dense
  GEMM with per-row experts reached 206.74 tok/s. Grouping experts
  raised this to 268.27 tok/s. With 2015 tokens the corresponding
  rates were 205.49 and 264.23 tok/s.
* **Rejected dense unroll.** Unrolling the BF16 and MXFP8 outer
  loop twice gave 270.79 vs 268.27 tok/s at 512 repeated tokens.
  A second test used BOS and 511 draws from Python
  `random.Random(42).randrange(100, 30000)` with a single generator.
  The baseline took 10.136 s, dense batching 2.526 s, grouped experts
  1.980 and 1.977 s, and the extra unroll 1.961 and 2.038 s. All
  33 IDs matched. With no consistent gain, the extra unroll was dropped.

### Reproduction and numerical checks

Retain the sequential executable and its matching `splash.metallib`
together before building the new version. Run from the repository root.

```sh
MODEL="$HOME/Documents/Strata/Models/NemoChonk-Nano"
make -j8
python3 dev/benchmarks/nemochonk_profile.py "$MODEL" --lengths 6 128 512 2015
python3 dev/benchmarks/nemochonk_profile.py "$MODEL" --compare /tmp/before/splash --lengths 6 6 6 2015
python3 dev/tests/nemochonk_batch.py "$MODEL" /tmp/before/splash build/splash
dev/tests/nemochonk_resident.sh "$MODEL"
```

The resident profile now reports one line per command, with `rows`
giving its actual token count. The benchmark also accepts sequential
binaries that omit this field. Tracing includes every vocabulary row and
all 72 residual snapshots in token order. Keep it separate from timing.

The batch regression compared prefixes of 1, 7, 8, 9, 15, 17 and
65 tokens with the sequential executable. Across those prefixes,
113,309,696 FP32 values were finite and byte-identical, including
the final partial tile after a full one and the first key after a
64-key boundary. Each prefix also gave the same nine greedy IDs with
tracing disabled. The original streaming regression passed all 33 IDs
and 47,367,168 FP32 values across the three-token reference and the
24-token English and Russian traces. These comparisons preserve the
previous native results, including the documented CPU near-tie.
They do not measure agreement with CUDA.

## Earlier sequential resident graph on M5 Max, 18 December 2026

The sequential measurements at `5f810d8d` used the same 128 GiB Mac,
40 GPU cores, checkpoint, six-token prompt and 32 measured decode steps. The streaming route is
still the default. To reproduce this historical run, use that revision with

```sh
make -j8
MODEL="$HOME/Documents/Strata/Models/NemoChonk-Nano"
echo '1 2599 9056 1398 10188 1460' | SPLASH_NANO_RESIDENT=1 \
  build/splash generate-native "$MODEL" 33 2
dev/tests/nemochonk_resident.sh "$MODEL"
python3 dev/benchmarks/nemochonk_profile.py "$MODEL"
```

| Change | 32 steps, s | Tokens/s | Host waits/step | Metal GiB |
| --- | ---: | ---: | ---: | ---: |
| Previous report, streaming median | 1.856 | 17.24 | 141 | 17.07 |
| Streaming reproduction with profiling | 1.954 | 16.38 | 141 | 17.07 |
| dad12089 preload all expert banks and embeddings | 1.506 | 21.25 | 141 | 53.90 |
| 2b6655d7 GPU top ten and two bank grids | 1.364 | 23.46 | 113 | 53.90 |
| 661a8753 one graph including GDP and attention | 1.042 | 30.71 | 1 | 54.16 |
| 344a6ada unroll ordered RMS accumulation | 0.736 | 43.48 | 1 | 54.16 |
| e6b5236f GPU argmax | 0.730 | 43.84 | 1 | 54.16 |
| c2fd0857 packed MXFP8 | 0.691 | 46.31 | 1 | 53.06 |
| Final build | 0.683 | 46.85 | 1 | 53.06 |

The first four new measurements through 661a8753 are single profiled runs.
The unroll row is one unprofiled run. Later rows give medians of three
unprofiled processes. The small argmax timing difference is within run
variation. It removes the CPU scan of 262144 logits, including the
non-finite check, and returns one ID. Final decode times were 0.682, 0.683 and 0.685 s.
The median first token took 4.437 s including startup. Streaming took
1.486 s in the profiled reproduction. A short one-shot invocation can
therefore finish sooner with streaming despite lower decode throughput.

The resident path reads all 28 pairs of 512-expert banks into shared
Metal buffers. A single SIMD group selects ten experts per routed layer,
uses the score bias only in ranking, and normalizes in selection order.
A second grid dimension indexes these experts directly. The graph
retains the weights, embedding, three residual streams, convolution
histories, GDP state and KV cache. The CPU updates token and position,
encodes the same dispatch list and waits once. This still incurs Metal
encoding work on each step. No intermediate activations cross to the
host in ordinary generation. Trace mode adds 72 snapshots.

The profiled streaming reproduction averaged 61.024 ms/step, including
10.200 ms exposed loading and 45.076 ms submitting and waiting, with
23.797 ms of GPU time. Resident decode has 1126 dispatches in one command.
The old individual host and isolated GPU counters report zero when their
work is inside this command. Only total GPU time is comparable. In a
separate run, macOS proc_pid_rusage (RUSAGE_INFO_V2) showed zero change
in disk bytes read and page-ins between receiving the first and last of
33 IDs. This is a measurement on this machine with free memory available.

### Numerical checks

The regression script compares streaming and resident IDs and every byte
of three FP32 traces. The inputs are the three-token reference, the
six-token English prefix extended by 18 greedy IDs, and the 24-token
Russian chat example. All 33 IDs and 47,367,168 floats matched. The
three-token trace and the ID list also matched the original hashes below.
This preserves the existing differences from the independent CPU model.

An early GPU sigmoid gave identical IDs but a different layer 67 on
the first trace. A higher precision exponential passed three positions
but still diverged on the extended English check. The final implementation
uses 128 intervals per octave, a split base and a quadratic remainder.
GDP decay is tabulated over the BF16 input domain. Another discrepancy
at position four, layer 32 came from separate product rounding in the
64-value gate norm. The recurrent matrices and inputs to that norm were
identical. Explicit FMA in the ordered sum restored agreement. These
checks do not establish bit identity for every prompt or OS version.

### Prefill and decode

Each row is a fresh profiled process with BOS and repeated IDs
`2599 9056 1398 10188 1460` truncated to the specified length. Setup
includes weight loading, graph construction and pipeline preparation.
Prefill includes the first GPU execution and one final vocabulary
projection. The next 32 positions are decode. EOS 262143 kept all runs
at 32 steps. The largest prompt reserves 33 outputs under the existing
2048-token limit. There is no context extension.

| Prompt | Setup s | Prefill s | Prefill tok/s | Decode s | Decode tok/s | GPU ms/decode | GPU time / decode wall |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 6 | 4.464 | 0.129 | 46.62 | 0.690 | 46.38 | 20.90 | 96.9% |
| 32 | 4.388 | 0.613 | 52.21 | 0.690 | 46.38 | 20.88 | 96.9% |
| 128 | 4.449 | 2.428 | 52.73 | 0.701 | 45.65 | 21.17 | 96.7% |
| 512 | 4.463 | 10.267 | 49.87 | 0.743 | 43.07 | 22.54 | 97.1% |
| 1024 | 4.454 | 20.924 | 48.94 | 0.796 | 40.20 | 24.15 | 97.1% |
| 2015 | 4.511 | 46.430 | 43.40 | 0.975 | 32.82 | 29.78 | 97.7% |

`generateTextSequence` calls `step` once per prompt ID. In `gpuStep`
all earlier positions submit the first 1121 dispatches. They omit the
readout, norm, vocabulary projection and two argmax passes. Projections
remain single-row GEMV. The matrix instructions replicate one activation
row. No prompt rows share a weight read through batched GEMM. GDP's
state dependency enforces ordering within a layer, while other input
projections and FFNs could process multiple rows together. The short
prompt rate includes initial GPU ramp-up. Single-run differences of a few
percent are less informative than the trend across the sweep.

### GPU activity and effective bandwidth

A separate run with 256 prompt positions and 256 decode steps sampled
AGXAccelerator Device Utilization about every 0.1 s, trimming 250 ms
from both ends of each phase. Prefill had 43 readings, mean 97.0% and
median 97%. Decode had 51, mean 95.4% and median 97%. Command GPU time
divided by measured step time was 96.4% and 96.9% respectively. The
driver reading covers the whole device. Neither metric measures SIMD
occupancy. GPU performance-state residency also varied during the run.
No idle time was recorded in the trimmed windows, yet only 12.2% of
prefill and 0% of decode was spent in P13, the highest observed active
state. These data alone cannot establish thermal throttling.

The [40-core M5 Max specification](https://support.apple.com/en-us/128107)
gives 614 GB/s. A separate read test streamed a 2 GiB float4 array
32 times per command with SIMD checksum reduction. Two sets of six
commands ranged from 420 to 583 GB/s, with a combined median near
567 GB/s. Direct AMC byte-counter subscription was unavailable in the
session. The table uses **effective weight bandwidth**, counting one
read of each used weight and scale, divided by elapsed time. It excludes
activation, KV and recurrent traffic, repeated loads and cache effects.
It cannot measure physical DRAM traffic or actual bus saturation.

A decode step consumes 8,102,215,680 useful projection bytes. At 0.690 s
for 32 steps this is 375.8 GB/s, 61.2% of the nominal bandwidth. The final unprofiled median of 0.683 s gives 379.6 GB/s. The
corresponding ideal weight-only time is 13.20 ms. Earlier prompt rows
consume 6,491,602,944 bytes each. Packing MXFP8 saves 1.101 GiB per
step while restoring the exact rounded BF16 operands inside GEMV.

### Kernel timings

The device exposed the Metal timestamp set at stage boundaries only.
A temporary measurement build opened one compute pass per dispatch in
the same command buffer and resolved paired start/end counter samples
after completion. The 33 IDs still matched. The 32 short decode steps
averaged 22.53 ms GPU and 26.41 ms wall under instrumentation versus
20.90 and 21.56 ms in the ordinary profiled sweep. Pass intervals can
overlap and include encoder overhead. Their sums are **not additive**.
The table reports mean summed intervals by family per step. The two
expert projections have identical useful weight sizes.

| Family | Passes | ms | Useful GB/s |
| --- | ---: | ---: | ---: |
| BF16 projections excluding vocabulary | 308 | 9.220 | 466 |
| MXFP4 experts W1 | 28 | 4.072 | 115 |
| MXFP4 experts W2 | 28 | 1.482 | 316 |
| MXFP8 projections | 96 | 3.222 | 391 |
| Vocabulary BF16 | 1 | 2.715 | 593 |
| RMS norms including gate | 161 | 2.067 | |
| GDP prepare and recurrence | 64 | 0.791 | |
| GDP convolutions | 96 | 0.269 | |
| Routing and latent rounding | 56 | 0.567 | |
| Expert reduction | 28 | 0.537 | |
| Residual reads and writes | 173 | 0.398 | |
| FFN activation | 60 | 0.257 | |
| KV, attention scores and output | 24 | 0.195 | |
| Embedding and argmax | 3 | 0.022 | |

A second instrumented run sampled selected windows in one 2015-token
prompt and the following 32 decode steps. Positions are one-based.

| Positions | Scores ms | Attention output ms | BF16 excluding vocabulary ms | Expert W1 ms |
| --- | ---: | ---: | ---: | ---: |
| 2–40 | 0.067 | 0.100 | 9.341 | 4.049 |
| 120–128 | 0.069 | 0.423 | 9.178 | 4.046 |
| 504–512 | 0.069 | 1.655 | 9.148 | 4.013 |
| 1016–1024 | 0.081 | 3.569 | 9.660 | 4.142 |
| 2016–2047 | 0.089 | 6.571 | 9.191 | 4.001 |

The next experiments suggested by these measurements are

1. Share softmax work across the 256 value channels of each attention
   head. Currently each channel rescans the scores and repeats the
   maxima, exponentials and denominator. Preserve the 64-key tile order
   and BF16 numerator rounding. This explains much of the context trend.
2. Tune MXFP4 W1 separately. Its 768-wide input has 12 steps split
   over eight SIMD groups, alternating one and two steps. W2 divides
   64 steps evenly. W1 launches 5120 groups versus 960 for W2 and
   pays more synchronization and reduction work per byte. The measured
   gap warrants testing different tiling with the same accumulation order.
3. For prefill, group independent rows by layer and expert. Keep GDP
   updates in causal order and test short batches against full traces.
   Weight reuse is the main opportunity left by sequential GEMV.
4. Dense BF16 and the output head already move weights efficiently.
   Ordered norms, small dispatches and repeated MMA rows explain why
   high GPU activity can coexist with lower overall useful bandwidth.

## Streaming iterations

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
