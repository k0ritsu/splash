"""Recompute prefill rates, with cold trials excluded."""

import json
from collections import defaultdict
from pathlib import Path
from statistics import median

for name, count in (("repeat", 6), ("code", 11), ("newer", 4), ("ab", 6)):
    rows = defaultdict(list)
    tokens = defaultdict(set)
    for line in Path(__file__).with_name(name + ".jsonl").read_text().splitlines():
        entry = json.loads(line)
        if "engine" not in entry or entry["run"] == "warmup":
            continue
        length = entry.get("length", 1024)
        assert abs(entry["tps"] * entry["seconds"] - length) < 1e-6
        tokens[length].add(entry["token"])
        rows[
            entry["engine"], entry.get("mode", "native"), length, entry["step"]
        ].append(entry["seconds"])
    assert len(rows) == count
    print(name, "first token IDs", dict(tokens))
    for (engine, mode, length, step), samples in rows.items():
        assert len(samples) == 3
        t = median(samples)
        print(
            f"{engine:6} {mode:15} {length} {step:4} {1000 * t:7.1f} ms  {length / t:6.1f} tok/s"
        )
