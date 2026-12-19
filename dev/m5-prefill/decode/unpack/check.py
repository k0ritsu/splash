"""Recompute the paired decode result and the isolated medians from the logs."""

import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

root = Path(__file__).resolve().parent


def runs(name):
    return [json.loads(line) for line in (root / name).read_text().splitlines()]


samples = defaultdict(list)
with (root / "replay.csv").open() as f:
    for row in csv.DictReader(f):
        if int(row["iteration"]) >= 4:
            samples[row["series"], row["operation"], row["variant"]].append(
                float(row["gpu_ms"])
            )
for key, values in sorted(samples.items()):
    assert len(values) == 12
    print(*key, f"{median(values):.6f}")

cross = runs("cross.jsonl")
short = runs("short.jsonl")
assert [r["tag"] for r in cross] == list("0110")
assert [r["tag"] for r in short] == list("OPPOPOOP")
for r in cross + short:
    assert r["input_sha256"] == cross[0]["input_sha256"]
    assert r["ids"] == cross[0]["ids"][: len(r["wall_gpu_ms"]) + 1]
for tag in "OP":
    print(
        "separate wall",
        tag,
        mean(r["decode_s"] / 0.096 for r in short if r["tag"] == tag),
    )
for field in (0, 1):
    for drop in (False, True):
        total = [[], []]
        for r in cross:
            assert len(r["wall_gpu_ms"]) == 192
            pair = [[], []]
            for i, times in enumerate(r["wall_gpu_ms"]):
                if drop and i % 8 == 0:
                    continue
                block = (r["n"] + i) // 8
                variant = (block ^ (block >> 1) ^ int(r["tag"])) & 1
                pair[variant].append(times[field])
                total[variant].append(times[field])
            print("paired", field, drop, *map(mean, pair))
        print("combined", field, drop, *map(mean, total))

old = runs("../ordered/steps.jsonl")[-1]
new = runs("accept.jsonl")[0]
for key in ("n", "window", "input_sha256", "ids"):
    assert old[key] == new[key]
for r in (old, new):
    assert len(r["ids"]) == 65
    print(
        "256K",
        r["prefill_s"],
        r["decode_s"] / 0.064,
        median(x[0] for x in r["wall_gpu_ms"]),
    )
