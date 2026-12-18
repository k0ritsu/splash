"""Measure resident Nano prefill and decode separately on a real checkpoint."""

import argparse
import os
import re
import statistics
import subprocess
from pathlib import Path


def measure(binary, model, length, label=""):
    # Keep the prompt prefix fixed across lengths, including the original six IDs.
    prompt = [1] + ([2599, 9056, 1398, 10188, 1460] * length)[: length - 1]
    result = subprocess.run(
        [binary, "generate-native", model, "33", "262143"],
        input=" ".join(map(str, prompt)),
        capture_output=True,
        text=True,
        env=dict(os.environ, SPLASH_NANO_PROFILE="1", SPLASH_NANO_RESIDENT="1"),
    )
    if result.returncode:
        raise RuntimeError(result.stderr)
    phases = re.search(r"resident setup=([\d.]+) prefill=([\d.]+)", result.stderr)
    decode = re.search(r"decode 32 tokens in ([\d.]+) s", result.stderr)
    steps = [
        dict(field.split("=") for field in line.split()[1:])
        for line in result.stderr.splitlines()
        if line.startswith("nano ")
    ]
    # Old sequential builds have one row per command and omit the field.
    rows = [int(s.get("rows", 1)) for s in steps]
    if not phases or not decode or sum(rows[:-32]) != length or rows[-32:] != [1] * 32:
        raise RuntimeError("Incomplete run or early EOS")
    if any(int(s["commands"]) != 1 or float(s["MiB"]) for s in steps):
        raise RuntimeError("Expected one submission and no weight loads per step")
    ids = [int(token) for token in result.stdout.splitlines()]
    if len(ids) != 33 or not all(0 <= token < 262144 for token in ids):
        raise RuntimeError("Expected 33 valid greedy IDs")
    setup, prefill = map(float, phases.groups())
    seconds = float(decode[1])
    gpu = statistics.mean(float(s["gpu"]) for s in steps[-32:])
    print(
        f"{label}{length},{setup:.6f},{prefill:.6f},{length / prefill:.2f},"
        f"{seconds:.3f},{32 / seconds:.2f},{gpu:.3f},{32 * gpu / seconds / 10:.2f}",
        flush=True,
    )
    return ids


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--binary", type=Path, default=Path("build/splash"))
    parser.add_argument(
        "--compare",
        type=Path,
        help="Profile this baseline first and require identical greedy IDs",
    )
    parser.add_argument(
        "--lengths", type=int, nargs="+", default=[6, 32, 128, 512, 1024, 2015]
    )
    args = parser.parse_args()
    if any(n < 1 or n > 2015 for n in args.lengths):
        parser.error("Use 1 to 2015 prompt tokens to leave room for 33 outputs")
    header = "tokens,setup_s,prefill_s,prefill_tps,decode_s,decode_tps,decode_gpu_ms,decode_gpu_pct"
    print("build," + header if args.compare else header)
    for n in args.lengths:
        if args.compare:
            expected = measure(args.compare, args.model, n, "baseline,")
            actual = measure(args.binary, args.model, n, "candidate,")
            if expected != actual:
                raise RuntimeError(
                    f"Different greedy IDs after {n} prompt tokens: {expected} vs {actual}"
                )
        else:
            measure(args.binary, args.model, n)
