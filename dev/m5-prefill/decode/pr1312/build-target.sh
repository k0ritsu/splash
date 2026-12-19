#!/bin/sh
set -eu
src=$(cd "$(dirname "$0")" && pwd)
out=$1
cd "$2"
set -- -std=c++20 -O3 -Iruntime -Iruntime/model -mmacosx-version-min=26.4 -fobjc-arc
xcrun clang++ "$@" -DSPLASH_BACKEND_INSTRUMENTATION -c runtime/metal/MetalBackend.mm -o "$out.o"
if [ -f runtime/model/NemoChonk.hpp ]; then set -- "$@" -DUPSTREAM; fi
xcrun clang++ "$@" -fno-access-control "$src/target.mm" "$out.o" build/engine/libsplash.a \
  -framework Foundation -framework Metal -framework IOKit -framework IOSurface -o "$out"
