"""Compare complete unmasked next-token distributions, using natural logs."""

import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

root = Path(sys.argv[1])


def read(name):
    return np.memmap(root / name, mode="r", dtype="<f4").reshape(-1, 262144)


def logp(x):
    y = x.astype(np.float64)
    y -= y.max(1, keepdims=True)
    return y - np.log(np.exp(y).sum(1, keepdims=True))


def compare(a, b, t):
    assert a.shape == b.shape and len(a) == len(t)
    rows = []
    for i in range(0, len(a), 8):
        x, y = map(logp, (a[i : i + 8], b[i : i + 8]))
        truth = t[i : i + 8]
        ix = np.arange(len(x))
        j, k = x.argmax(1), y.argmax(1)
        p, q = np.exp(x), np.exp(y)
        rows.append(
            np.column_stack(
                [
                    j == k,
                    j == truth,
                    k == truth,
                    -x[ix, truth],
                    -y[ix, truth],
                    (p * (x - y)).sum(1),
                    abs(p - q).sum(1) / 2,
                    (q * (y - x)).sum(1),
                ]
            )
        )
    out = np.vstack(rows)
    assert np.isfinite(out).all()
    return out


def report(key, r):
    print(
        key,
        len(r),
        *r[:, :3].sum(0).astype(int),
        *np.exp(r[:, 3:5].mean(0)).round(5),
        *r[:, 5:].mean(0).round(7),
    )


print("A/B case N same correctA correctB pplA pplB KL_AB TV KL_BA")
allrows = defaultdict(list)
for case in ("code", "docs", "tools", "prose_en", "tail2048", "tail512"):
    tail = case.startswith("tail")
    t = np.loadtxt(root / (("code" if tail else case) + ".ids"), dtype=int)
    t = t[2048:2113] if tail else t[1:129]
    a, b = [read(e + "." + case) for e in ("local", "pr")]
    r = compare(a, b, t)
    report("local/pr " + case, r)
    if tail:
        if case == "tail512":
            for e in ("local", "pr"):
                report(
                    e + " 2048/512",
                    compare(read(e + ".tail2048"), read(e + ".tail512"), t),
                )
        continue
    allrows["local/pr"].append(r)
    ref = np.load(root / ("ref-" + case + ".npz"))["logits"]
    for e, v in [("local", a), ("pr", b)]:
        r = compare(ref, v[: len(ref)], t[: len(ref)])
        report("cpu/" + e + " " + case, r)
        allrows["cpu/" + e].append(r)
for key, rows in allrows.items():
    report(key + " all", np.vstack(rows))
for e in ("local", "pr"):
    with open(root / (e + ".csv")) as f:
        ids = [
            int(r["id"])
            for r in csv.DictReader(f)
            if r["round"] == "1" and r["length"] == "2048"
        ]
    print(e, "wall vs dump matches", sum(ids == read(e + ".tail2048").argmax(1)))
for i, j in [(0, 1), (0, 2), (2, 3)]:
    a, b = [read("pr2.resume" + str(k)) for k in (i, j)]
    print(
        i,
        j,
        a.argmax(),
        b.argmax(),
        np.count_nonzero(a != b),
        np.max(abs(a - b)),
        abs(np.exp(logp(a)) - np.exp(logp(b))).sum() / 2,
    )
code = np.loadtxt(root / "code.ids", dtype=int)
for n in (2048, 8192, 32768):
    picks = []
    for e in ("local", "pr"):
        with (root / (e + ".csv")).open() as f:
            picks.append(
                np.array(
                    [
                        int(r["id"])
                        for r in csv.DictReader(f)
                        if r["round"] == "1" and int(r["length"]) == n
                    ]
                )
            )
    print(
        n,
        "first pass agreement, hits local, hits pr",
        sum(picks[0] == picks[1]),
        *[sum(v == code[n : n + 65]) for v in picks],
    )
