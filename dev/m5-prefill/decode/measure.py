"""Measure resident Fast on the pinned Code IDs. Each launch takes the GPU lock."""

import argparse
import fcntl
import hashlib
import itertools
import json
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "dev/benchmarks"))
from nemochonk_long import EOS, prompt_cycle  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("binary", type=Path)
parser.add_argument("tag")
parser.add_argument(
    "--lengths", nargs="+", type=int, default=[2048, 32768, 131072, 262144]
)
parser.add_argument("--decode", type=int, default=64)
parser.add_argument(
    "--model", type=Path, default=Path.home() / "Documents/Strata/Models/NemoChonk-Nano"
)
parser.add_argument("--save-inputs", type=Path)
args = parser.parse_args()
cycle = prompt_cycle(args.model, "code")
for n in args.lengths:
    ids = [1, *itertools.islice(itertools.cycle(cycle), n - 1)]
    data = " ".join(map(str, ids)) + "\n"
    if args.save_inputs:
        args.save_inputs.mkdir(exist_ok=True, parents=True)
        (args.save_inputs / str(n)).write_text(data)
    window = 2040 if n == 262144 else 2048
    env = {k: v for k, v in os.environ.items() if not k.startswith("SPLASH_NANO_")}
    env.update(
        SPLASH_NANO_FAST="1",
        SPLASH_NANO_PROFILE="1",
        SPLASH_NANO_WINDOW=str(window),
        SPLASH_NANO_RESIDENT="1",
    )

    with open("/tmp/splash-m5-gpu.lock", "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        result = subprocess.run(
            [
                args.binary,
                "generate-native",
                args.model,
                str(args.decode + 1),
                str(EOS),
            ],
            input=data,
            text=True,
            capture_output=True,
            env=env,
        )
    if result.returncode:
        raise RuntimeError(result.stderr)
    tokens = list(map(int, result.stdout.split()))
    times = re.findall(
        r"^nano wall=([\d.]+).*? gpu=([\d.]+).*? rows=1$", result.stderr, re.M
    )
    if len(tokens) != args.decode + 1 or len(times) < args.decode:
        raise ValueError("Incomplete decode")
    print(
        json.dumps(
            dict(
                tag=args.tag,
                n=n,
                window=window,
                input_sha256=hashlib.sha256(data.encode()).hexdigest(),
                prefill_s=float(re.search(r"prefill=([.0-9]+)", result.stderr)[1]),
                decode_s=float(re.search(r"tokens in ([.0-9]+)", result.stderr)[1]),
                ids=tokens,
                wall_gpu_ms=[list(map(float, x)) for x in times[-args.decode :]],
            )
        ),
        flush=True,
    )
