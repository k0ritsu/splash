"""Instrument a saved Nano source outside the tree, reusing its matching metallib."""

import fcntl
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from code import MODEL, ROOT, code_ids


def build(path):
    source = (path / "NemoChonk.mm").read_text()
    for marker, insert in [
        ("  Buffer storage(", "  std::vector<Buffer> state;\n"),
        (
            "    return b;\n  }\n\n  void gpuNorm",
            """
    if (name == "GDP state" || name == "conv history" || name == "KV cache")
      state.push_back(b);
""",
        ),
        (
            "  int promptSteps(",
            """
  void resetPrompt() {
    stepIndex = 0;
    for (auto &b : state) std::memset(b.contents(), 0, b.sizeBytes());
  }
""",
        ),
        (
            "  emit(next);\n  int count",
            """
  for (int i = 0; i < 10; ++i) {
    std::this_thread::sleep_for(std::chrono::milliseconds(1250));
    model.resetPrompt();
    if (model.promptSteps(prompt, observe) != next) throw std::runtime_error("ID changed");
  }
""",
        ),
    ]:
        if source.count(marker) != 1:
            raise ValueError(marker)
        source = source.replace(marker, insert + marker)
    if os.getenv("M5_CONTINUOUS") == "1":
        source = source.replace(
            "std::this_thread::sleep_for(std::chrono::milliseconds(1250));", ""
        )
    src = path / "repeat.mm"
    src.write_text("#include <thread>\n" + source)
    subprocess.run(
        [
            *"xcrun -sdk macosx clang++ -std=c++20 -O3 -Iruntime -Iruntime/model -mmacosx-version-min=26.4 -fobjc-arc".split(),
            src,
            "build/engine/main.o",
            "build/engine/libsplash.a",
            *"-framework Foundation -framework Metal -framework IOKit -framework IOSurface -o".split(),
            path / "repeat",
        ],
        cwd=ROOT,
        check=True,
    )


def measure(path, ids, run):
    env = {k: v for k, v in os.environ.items() if not k.startswith("SPLASH_NANO_")}
    env.update(SPLASH_NANO_RESIDENT="1", SPLASH_NANO_FAST="1", SPLASH_NANO_PROFILE="1")
    p = subprocess.run(
        [path / "repeat", "generate-native", MODEL, "1", "262143"],
        input=ids,
        text=True,
        capture_output=True,
        env=env,
    )
    samples = re.findall(
        r"nano wall=([\d.]+).*? gpu=([\d.]+).*? commands=1 dispatches=(\d+) rows=1024",
        p.stderr,
    )
    if p.returncode or p.stdout.strip() != "9178" or len(samples) != 11:
        raise RuntimeError(p.stderr)
    print(
        json.dumps(
            dict(
                variant=path.name,
                run=run,
                token=int(p.stdout),
                setup_s=float(re.search(r"resident setup=(\S+)", p.stderr)[1]),
                dispatches=int(samples[0][2]),
                warmups=2,
                wall_gpu_ms=[[float(w), float(g)] for w, g, _ in samples],
            )
        ),
        flush=True,
    )


if __name__ == "__main__":
    paths = [Path(p).resolve() for p in sys.argv[1:]]
    ids = " ".join(map(str, code_ids(MODEL)[:1024]))
    for path in paths:
        build(path)
    with open("/tmp/splash-m5-gpu.lock", "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for run in range(3):
            time.sleep(10 if run else 20)
            for path in paths[run:] + paths[:run]:
                measure(path, ids, run)
