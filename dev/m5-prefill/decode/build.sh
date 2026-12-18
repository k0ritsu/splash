#!/bin/sh
# Build the temporary diagnostic executable against the current engine.
# Run from the repository root after make build/splash build/splash.metallib.
set -eu
out=${1:?expected a separate output directory}
mkdir -p "$out"
python3 - "$out" <<'PY'
from pathlib import Path
import sys
bench = Path("dev/m5-prefill/decode")
s = Path("runtime/model/NemoChonk.mm").read_text()
for anchor, filename in [
    ("    for (uint32_t r = start; r < rows; ++r) {", "dump.inc"),
    ("    profile.report(rows);", "replay.inc"),
]:
    assert s.count(anchor) == 1
    s = s.replace(anchor, (bench / filename).read_text() + anchor)
(Path(sys.argv[1]) / "diagnostic.mm").write_text(s)
PY
xcrun clang++ -std=c++20 -O3 -Wall -Wextra -Werror -Iruntime -Iruntime/model \
    -mmacosx-version-min=26.4 -fobjc-arc "$out/diagnostic.mm" build/engine/main.o \
    build/engine/libsplash.a -framework Foundation -framework Metal -framework IOKit \
    -framework IOSurface -o "$out/splash"
cp build/splash.metallib "$out/"
