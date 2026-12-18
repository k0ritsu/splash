"""Check Nano prefill boundaries and greedy replay across DSA activation.

    python3 dev/tests/nemochonk_continuation.py

Uses the benchmark's Code prompt and takes the same exclusive GPU lock.
"""

import argparse
import fcntl
import json
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "dev/benchmarks"))
from nemochonk_long import EOS, prompt_cycle  # noqa: E402


def generate(model, mode, window, ids, count):
    env = {k: v for k, v in os.environ.items() if not k.startswith("SPLASH_NANO_")}
    env.update(SPLASH_NANO_RESIDENT="1", SPLASH_NANO_WINDOW=str(window))
    if mode != "ordered8":
        env["SPLASH_NANO_" + mode.upper()] = "1"
    output = subprocess.check_output(
        [ROOT / "build/splash", "generate-native", model, str(count), str(EOS)],
        env=env,
        input=" ".join(map(str, ids)),
        text=True,
    )
    tokens = list(map(int, output.split()))
    assert len(tokens) == count and all(0 <= t < EOS for t in tokens)
    print(
        json.dumps(dict(mode=mode, window=window, prompt=len(ids), ids=tokens)),
        flush=True,
    )
    return tokens


def verify_scores(model, mode, corpus):
    window = {"ordered8": 521, "fast": 2048, "adaptive": 256}[mode]
    ids = corpus[: 2057 if mode == "adaptive" else 4096]
    env = {k: v for k, v in os.environ.items() if not k.startswith("SPLASH_NANO_")}
    env.update(
        SPLASH_NANO_RESIDENT="1",
        SPLASH_NANO_WINDOW=str(window),
        SPLASH_NANO_VERIFY_DSA="1",
    )
    if mode != "ordered8":
        env["SPLASH_NANO_" + mode.upper()] = "1"
    result = subprocess.run(
        [ROOT / "build/splash", "generate-native", model, "5", str(EOS)],
        env=env,
        input=" ".join(map(str, ids)),
        text=True,
        capture_output=True,
        check=True,
    )
    samples = re.findall(
        r"DSA visible=(\d+) max_error=([\d.e+-]+) fp64_common=(\d+)", result.stderr
    )
    assert len(samples) == {"ordered8": 112, "fast": 48, "adaptive": 48}[mode]
    assert all(int(common) == 2048 for _, _, common in samples)
    print(
        json.dumps(
            dict(
                mode=mode,
                window=window,
                prompt=len(ids),
                samples=len(samples),
                max_error=max(float(error) for _, error, _ in samples),
                min_common=min(int(common) for _, _, common in samples),
            )
        ),
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        type=Path,
        default=Path.home() / "Documents/Strata/Models/NemoChonk-Nano",
    )
    parser.add_argument(
        "--modes",
        nargs="+",
        default=["ordered8", "fast"],
        choices=["ordered8", "fast", "adaptive"],
    )
    parser.add_argument(
        "--scores", action="store_true", help="Check GPU scores against host FP64"
    )
    args = parser.parse_args()
    corpus = [1, *prompt_cycle(args.model, "code")[:4095]]
    prompt = corpus[:2057]
    assert len(prompt) == 2057
    with open("/tmp/splash-m5-gpu.lock", "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for mode in args.modes:
            if args.scores:
                verify_scores(args.model, mode, corpus)
                continue
            # Replay five decode tokens through prefill. Both tails use
            # the same dense projection path and a partial MMA tile.
            ids = generate(args.model, mode, 2048, prompt, 17)
            replay = generate(args.model, mode, 2048, prompt + ids[:5], 12)
            assert replay == ids[5:], (mode, "prefill/decode mismatch")
            if mode != "fast":
                # A non-divisor puts the transition inside a prefill window.
                split = generate(args.model, mode, 521, prompt, 17)
                assert split == ids, (mode, "window mismatch")


if __name__ == "__main__":
    main()
