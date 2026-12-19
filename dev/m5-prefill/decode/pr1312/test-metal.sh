#!/bin/sh
set -eu
src=$(cd "$(dirname "$0")" && pwd)
out=$1
cd "$2"
for test in delta_product sparse_select verify; do
  file=dev/tests/engine/${test}_metal_test.mm
  if [ "$test" = verify ]; then file="$src/verify.mm"; fi
  xcrun clang++ -std=c++20 -O3 -fobjc-arc -Iruntime -Idev/tests/engine -mmacosx-version-min=26.4 \
    "$file" build/engine/libsplash.a -framework Foundation -framework Metal \
    -framework IOKit -framework IOSurface -o "$out/$test"
  if [ "$test" = verify ]; then
    "$out/$test" build/splash.metallib "$3" "$out/code.ids"
  else
    "$out/$test" build/splash.metallib
  fi
done
