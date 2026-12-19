"""Summarize wall measurements by run and aggregate the isolated dispatch profiles."""

import csv
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

root = Path(sys.argv[1])
profiles = defaultdict(list)
for e in ("local", "pr"):
    groups = defaultdict(list)
    for run in (e, e + "2"):
        times = defaultdict(list)
        with (root / (run + ".csv")).open() as f:
            for r in csv.DictReader(f):
                if int(r["round"]):
                    times[int(r["length"]), int(r["round"]), r["stage"]].append(
                        float(r["ms"])
                    )
        for (n, i, stage), v in times.items():
            assert len(v) == (1 if stage == "prefill" else 64)
            groups[n, stage].append(mean(v))
    for k, v in groups.items():
        print(
            e,
            *k,
            *[round(x, 4) for x in v],
            "median",
            round(median(v), 4),
            "tokens/s",
            round((k[0] if k[1] == "prefill" else 1) * 1000 / median(v), 2),
        )
    rot = defaultdict(list)
    with (root / (e + "2.rotation")).open() as f:
        for w, i, hot, t in csv.reader(f):
            if int(i) >= 4:
                rot[w, hot].append(float(t))
    for k, v in rot.items():
        print(e, "W" + k[0], "hot" if int(k[1]) else "rotate", median(v))
    with (root / (e + ".gpu")).open() as f:
        for stage, i, name, t in csv.reader(f):
            profiles[e, stage, i, name].append(float(t))
with (root / "dispatch.csv").open("w") as f:
    print("engine,stage,step,kernel,count,total_us", file=f)
    for k, v in sorted(profiles.items()):
        print(*k, len(v), round(sum(v), 3), sep=",", file=f)
