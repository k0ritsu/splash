#!/bin/sh
set -eu
src=$(cd "$(dirname "$0")" && pwd)
out=$1
cd "$2"
for test in sampling images release; do
  xcrun clang++ -std=c++20 -O2 -Iruntime -Idev/tests/engine -fno-access-control -mmacosx-version-min=26.4 \
    "$src/$test.cpp" build/engine/libsplash.a -framework Foundation -framework Metal \
    -framework IOKit -framework IOSurface -o "$out/$test"
  "$out/$test"
done
