"""Compare the sparse suffix of 2560-row Nano Code traces with fixed next IDs."""

import json
import sys
from pathlib import Path

import numpy as np

VOCAB = 262144
WIDTH = 72 * 9216 + 3072 + VOCAB
work = Path(sys.argv[1])
ids = list(map(int, (work / "32768").read_text().split()))[2049:2561]
assert len(ids) == 512


def logits(label):
    if label == "mlx":
        return np.memmap(work / "mlx.f32", "<f4", "r", shape=(512, VOCAB))
    data = np.memmap(work / f"{label}.trace", "<f4", "r", shape=(2560, WIDTH))
    return data[2048:, -VOCAB:]


def compare(ref, test):
    left, right = logits(ref), logits(test)
    kl, tv, squared, peak, hits, losses = [], [], 0, 0, 0, np.zeros(2)
    for target, a, b in zip(ids, left, right, strict=True):
        x = np.array([a, b], dtype=np.float64)
        assert np.isfinite(x).all()
        hits += int(a.argmax() == b.argmax())
        diff = x[0] - x[1]
        peak = max(peak, abs(diff).max())
        squared += (diff * diff).sum()
        x -= x.max(axis=1, keepdims=True)
        x -= np.log(np.exp(x).sum(axis=1, keepdims=True))
        losses -= x[:, target]
        p, q = np.exp(x)
        tv.append(abs(p - q).sum() / 2)
        kl.append((p * (x[0] - x[1])).sum())
    print(
        json.dumps(
            dict(
                reference=ref,
                candidate=test,
                rows=len(ids),
                top1=hits,
                max_error=float(peak),
                rmse=np.sqrt(squared / left.size),
                kl=np.mean(kl),
                tv=np.mean(tv),
                max_tv=max(tv),
                ppl=np.exp(losses / len(ids)).tolist(),
            )
        ),
        flush=True,
    )


for name in sys.argv[2:]:
    compare("base", name)
    if name in {"ordered", "mlx"} and (work / "pre.trace").exists():
        compare(name, "pre")
