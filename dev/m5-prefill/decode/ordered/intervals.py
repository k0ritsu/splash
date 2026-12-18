"""Split overlapping encoder timestamps equally. Pass old and new logs in order."""

import collections
import csv
import sys
from pathlib import Path

w = csv.writer(sys.stdout, lineterminator="\n")
w.writerow(
    [
        "tag",
        "iteration",
        "operation",
        "dispatches",
        "share_ms",
        "encoder_ms",
        "exclusive_ms",
    ]
)
for src, tag in zip(sys.argv[1:], ("8eb532c2", "final"), strict=True):
    batches = []
    for line in Path(src).read_text().splitlines():
        if line.startswith("total "):
            _, n, ms = line.split()
            batches.append((float(ms), []))
        if line.startswith("stamp "):
            _, name, a, b = line.split()
            batches[-1][1].append((name, int(a), int(b)))
    assert len(batches) == 9
    for i, (ms, stamps) in enumerate(batches):
        assert len(stamps) == int(n)
        sums = collections.defaultdict(lambda: [0, 0, 0, 0])
        events = []
        for j, (name, a, b) in enumerate(stamps):
            assert a <= b
            sums[name][0] += 1
            sums[name][2] += b - a
            events.extend([(a, 1, j), (b, -1, j)])
        active = set()
        prev = min(events)[0]
        elapsed = 0
        for t, sign, j in sorted(events):
            if active:
                elapsed += t - prev
                for k in active:
                    s = sums[stamps[k][0]]
                    s[1] += (t - prev) / len(active)
                    if len(active) == 1:
                        s[3] += t - prev
            if sign == 1:
                active.add(j)
            else:
                active.remove(j)
            prev = t
        sums["gaps"] = [0, round(ms * 1e6) - elapsed, 0, 0]
        for op, (k, dt, enc, ex) in sums.items():
            w.writerow([tag, i, op, k, round(dt / 1e6, 8), enc / 1e6, ex / 1e6])
