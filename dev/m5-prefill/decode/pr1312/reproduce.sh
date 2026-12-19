#!/bin/sh
# Run from the local checkout. Arguments are absolute paths to an empty output
# directory, an extracted PR, the Mistral sources and a CPU Python with torch.
set -eu
out=$1
pr=$2
ref=$3
py=$4
model="$HOME/Documents/Strata/Models/NemoChonk-Nano"
src=$PWD/dev/m5-prefill/decode/pr1312
test -d "$out" && test -z "$(ls -A "$out")" || exit 2
test "$(git -C "$ref" rev-parse HEAD)" = 16916ca8d880553d3fa46e40715654c1b6d2f2c3
unset REVERSE CHECK_PACKED
.venv/bin/python -B "$src/inputs.py" "$out"
(cd "$out" && head -4 "$src/results/manifest.txt" | shasum -a 256 -c -)
sh "$src/build-target.sh" "$out/local" "$PWD"
sh "$src/build-target.sh" "$out/pr" "$pr"
for run in pr local local2 pr2; do
  engine=${run%2}
  root=$PWD
  if [ "$engine" = pr ]; then root=$pr; fi
  if [ "$engine" != "$run" ]; then export REVERSE=1; fi
  /usr/bin/time -l "$out/$engine" "$model" "$root/build/splash.metallib" "$out" "$run" 2>"$out/$run.log"
done
unset REVERSE
CHECK_PACKED="$src/weights.csv" "$out/local" "$model" "$PWD/build/splash.metallib" "$out" hash >"$out/resident.sha256"
sh "$src/test-metal.sh" "$out" "$pr" "$model"
sh "$src/test-cpu.sh" "$out" "$pr"
for name in docs code tools prose_en; do
  "$py" -B -c 'import torch,runpy; torch.set_num_threads(5); runpy.run_path("dev/nemochonk_reference.py",run_name="__main__")' \
    --tokens $(cut -d' ' -f1-24 "$out/$name.ids") --dump "$out/ref-$name.npz" >"$out/ref-$name.log"
done
export PYTHONPATH=$PWD
"$py" -B "$src/scales.py" "$ref" "$model" "$out/resident.sha256"
"$py" -B "$src/moe.py" "$ref" "$model" "$out/ref-docs.npz"
"$py" -B "$src/timing.py" "$out"
"$py" -B "$src/metrics.py" "$out"
