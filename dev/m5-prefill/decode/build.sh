#!/bin/sh
# Build the temporary diagnostic executable against the current engine.
# Run from the repository root after make build/splash build/splash.metallib.
set -eu
out=${1:?expected a separate output directory}
mkdir -p "$out"
python3 - "$out" "${2:-runtime/model/NemoChonk.mm}" <<'PY'
from pathlib import Path
import sys
bench = Path("dev/m5-prefill/decode")
s = Path(sys.argv[2]).read_text()
# Optional short proxy for a 256K decode. Repeat populated K and KV
# planes before the first single-row step, without timing the copies.
anchor = "  Nano model(directory, library, prompt.size(), prompt.size() + limit);"
assert s.count(anchor) == 1
s = s.replace(anchor, """
  const char *proxy = std::getenv("NANO_PROXY");
  if (proxy && (prompt.size() != 2048 || limit != 2 || !std::getenv("NANO_REPLAY")))
    throw std::invalid_argument("NANO_PROXY requires NANO_REPLAY, 2048 inputs and two outputs");
  // The original timestamp run reserved 96 rows beyond the 256K prefix.
  const unsigned total = proxy && std::string_view(proxy) == "262240" ? 262240 : 262144 + limit;
  Nano model(directory, library, prompt.size(), proxy ? total : prompt.size() + limit);
""")
anchor = "    if (!continuing) {"
assert s.count(anchor) == 1
s = s.replace(anchor, (bench / "proxy.inc").read_text() + anchor)
for anchor, filename in [
    ("    for (uint32_t r = start; r < rows; ++r) {", "dump.inc"),
    ("    profile.report(rows);", "ordered/dense.inc"),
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
