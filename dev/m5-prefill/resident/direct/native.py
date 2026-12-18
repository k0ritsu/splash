"""Build a read-only route observer outside the checkout and capture native traces."""

import fcntl
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from code import CORPUS, MODEL, ROOT, WIDTH, code_ids, encode

from corpora import tool_calls


def inputs():
    novel = CORPUS.with_name("novel_en.txt").read_text()
    start = novel.index("Call me Ishmael")
    return dict(
        code_python=code_ids(MODEL)[:1024],
        docs=encode(MODEL, (ROOT / "docs/internals.md").read_text()[:32000])[:1024],
        tools=encode(MODEL, tool_calls())[:1024],
        prose_en=encode(MODEL, novel[start : start + 32000])[:1024],
        novel_en=encode(MODEL, novel[:32000])[:1024],
    )


def build(work, observer=None):
    text = (ROOT / "runtime/model/NemoChonk.mm").read_text()
    marker = "        timing.gpuSeconds += seconds;"
    assert text.count(marker) == 1
    observer = observer or """        if (d.pipelineName == "nano_route") {
          auto *file = std::fopen(std::getenv("ROUTE_FILE"), "ab");
          if (!file) std::abort();
          const auto count = rows * layout::routes;
          if (std::fwrite(ids.contents(), 4, count, file) != count ||
              std::fwrite(factors.contents(), 4, count, file) != count ||
              std::fclose(file)) std::abort();
        }
"""
    src = work / "observer.mm"
    src.write_text(text.replace(marker, observer + marker))
    cmd = "xcrun -sdk macosx clang++ -std=c++20 -O3 -Wall -Wextra -Werror -Iruntime -Iruntime/model -mmacosx-version-min=26.4 -fobjc-arc".split()
    subprocess.run(
        [
            *cmd,
            src,
            "build/engine/main.o",
            "build/engine/libsplash.a",
            *"-framework Foundation -framework Metal -framework IOKit -framework IOSurface -o".split(),
            work / "splash",
        ],
        cwd=ROOT,
        check=True,
    )
    shutil.copyfile(ROOT / "build/splash.metallib", work / "splash.metallib")


def main(work):
    build(work)
    cases = inputs()
    (work / "ids.json").write_text(json.dumps(cases))
    env = {k: v for k, v in os.environ.items() if not k.startswith("SPLASH_NANO_")}
    with open("/tmp/splash-m5-gpu.lock", "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for case, tokens in cases.items():
            assert len(tokens) == 1024
            for mode in ("ordered", "fast"):
                prefix = work / f"{case}-{mode}"
                route = prefix.with_suffix(".routes")
                route.write_bytes(b"")
                env.update(
                    SPLASH_NANO_RESIDENT="1",
                    SPLASH_NANO_FAST=str(int(mode == "fast")),
                    SPLASH_NANO_KERNEL_PROFILE="1",
                    ROUTE_FILE=str(route),
                )
                with prefix.with_suffix(".trace").open("wb") as out:
                    subprocess.run(
                        [
                            work / "splash",
                            "generate-native",
                            MODEL,
                            "1",
                            "262143",
                            "--trace",
                        ],
                        env=env,
                        input=" ".join(map(str, tokens)).encode(),
                        stdout=out,
                        check=True,
                    )
                assert route.stat().st_size == 28 * 1024 * 10 * 8
                assert Path(out.name).stat().st_size == 1024 * WIDTH * 4
                print(prefix, flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
