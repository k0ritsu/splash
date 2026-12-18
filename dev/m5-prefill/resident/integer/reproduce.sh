#!/bin/sh
# From the repository root, use a fresh scratch directory per corpus.
set -eu
D="${1:?scratch directory}"
mkdir -p "$D"
D=$(cd "$D" && pwd)
I=dev/m5-prefill/resident/integer
LIB="$PWD/build/splash.metallib"
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=2
.venv/bin/python3 "$I/capture.py" "$D" "${2:-code_python}"
.venv/bin/python3 "$I/refine.py" pack "$D"
for mode in refine inplace; do
  flag=
  if [ "$mode" = inplace ]; then flag=-DIN_PLACE; fi
  xcrun metal -std=metal4.0 -O3 -fno-fast-math $flag -Iruntime "$I/refine.metal" -o "$D/$mode.metallib"
done
for name in refine replay; do
  clang++ -std=c++20 -O3 -fobjc-arc -Iruntime -framework Metal -framework Foundation "$I/$name.mm" -o "$D/$name"
done
(cd "$D" && ./refine > refine-time.jsonl && ./replay "$LIB" > replay.jsonl)
python3 "$I/gather.py" "$D" > "$D/gather.jsonl"
.venv/bin/python3 "$I/refine.py" check "$D" > "$D/refine.jsonl"
