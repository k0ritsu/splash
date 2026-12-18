"""Pairwise full-vocabulary and top-10 routing comparisons. All rows are zero-based."""

import hashlib
import itertools
import json
import sys
from pathlib import Path

import numpy as np

N, V, L, H = 1024, 262144, 72, 9216
BACKENDS = ["ordered", "fast", "mlx", "omlx", "gdp1", "w21"]
PAIRS = list(itertools.combinations(BACKENDS[:4], 2)) + [
    ("mlx", "gdp1"),
    ("mlx", "w21"),
]


def trace(prefix):
    def read(ext):
        return np.memmap(prefix.with_suffix(ext), dtype="<f4", mode="r")

    if prefix.with_suffix(".trace").exists():
        data = read(".trace").reshape(N, L * H + 3072 + V)
        return data[:, -V:], data[:, : L * H].reshape(N, L, H)
    return read(".logits").reshape(N, V), read(".layers").reshape(L, N, H).transpose(
        1, 0, 2
    )


def routes(prefix):
    data = np.fromfile(prefix.with_suffix(".routes"), dtype="<u4").reshape(28, 2, N, 10)
    ids = data[:, 0]
    w = data[:, 1].view("<f4").astype(float)
    assert ids.max() < 512 and (np.diff(np.sort(ids, axis=-1), axis=-1) > 0).all()
    assert np.isfinite(w).all() and (w >= 0).all()
    assert np.allclose(w.sum(-1), 3.16, rtol=0.01)
    return ids, w / w.sum(-1, keepdims=True)


def route_diff(a, b):
    i, x = a
    j, y = b
    matches = i[..., None] == j[..., None, :]
    missing = 10 - matches.sum(axis=(-1, -2))
    overlap = np.where(matches, np.minimum(x[..., None], y[..., None, :]), 0).sum(
        axis=(-1, -2)
    )
    tv = np.clip(1 - overlap, 0, 1)
    tv[((i == j) & (x == y)).all(axis=-1)] = 0
    return missing, tv


def metrics(work, case, ids, pooled):
    prefix = {k: work / f"{case}-{k}" for k in BACKENDS}
    traces = {k: trace(p) for k, p in prefix.items()}
    experts = {k: routes(p) for k, p in prefix.items()}
    data = {pair: [] for pair in PAIRS}
    loss = {k: [] for k in BACKENDS}
    top = {k: [] for k in BACKENDS}
    for start in range(0, N, 16):
        logs, probs = {}, {}
        for key, (scores, _) in traces.items():
            x = scores[start : start + 16].astype(float)
            assert np.isfinite(x).all()
            top[key].extend(x.argmax(1).tolist())
            x -= x.max(1, keepdims=True)
            p = np.exp(x)
            z = p.sum(1, keepdims=True)
            logs[key] = x - np.log(z)
            probs[key] = p / z
            targets = ids[start + 1 : start + 17]
            loss[key].extend(-logs[key][np.arange(len(targets)), targets])
        for a, b in PAIRS:
            diff = logs[a] - logs[b]
            data[a, b].append(
                np.stack(
                    [
                        np.abs(probs[a] - probs[b]).sum(1) / 2,
                        (probs[a] * diff).sum(1),
                        -(probs[b] * diff).sum(1),
                    ]
                )
            )
    yield dict(
        corpus=case,
        ids_sha256=hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
        ppl={k: float(np.exp(np.mean(v))) for k, v in loss.items()},
    )
    for a, b in PAIRS:
        tv, kl, rev = np.concatenate(data[a, b], axis=1)
        peak = int(tv.argmax())
        missing, rtv = route_diff(experts[a], experts[b])
        if case in ("code_python", "docs", "tools"):
            pooled[a, b].append(tv)
        rows = [peak]
        for r in {"prose_en": [904, 273], "tools": [899, 470]}.get(case, []):
            if r not in rows:
                rows.append(r)
        points = []
        for r in rows:
            x, y = [traces[k][1][r].astype(float) for k in (a, b)]
            rel = np.linalg.norm(x - y, axis=1) / np.linalg.norm(x, axis=1)
            assert np.isfinite(rel).all()
            points.append(
                dict(
                    row=r,
                    tv=tv[r],
                    kl=kl[r],
                    top1=[top[a][r], top[b][r]],
                    replaced_by_block=missing[:, r].tolist(),
                    relative_l2=rel.round(9).tolist(),
                )
            )
        yield dict(
            corpus=case,
            a=a,
            b=b,
            kl=kl.mean(),
            reverse_kl=rev.mean(),
            mean_tv=tv.mean(),
            p95_tv=np.percentile(tv, 95),
            p99_tv=np.percentile(tv, 99),
            max_tv=tv[peak],
            peak=peak,
            above_025=int((tv > 0.25).sum()),
            above_05=int((tv > 0.5).sum()),
            top1_matches=int(np.equal(top[a], top[b]).sum()),
            changed_sets=int((missing > 0).sum()),
            replaced=int(missing.sum()),
            route_tv=rtv.mean(),
            changed_by_block=(missing > 0).sum(1).tolist(),
            tokens_with_changes=int((missing > 0).any(0).sum()),
            points=points,
        )


if __name__ == "__main__":
    work = Path(sys.argv[1])
    pooled = {pair: [] for pair in PAIRS}
    for case, ids in json.loads((work / "ids.json").read_text()).items():
        for result in metrics(work, case, ids, pooled):
            print(json.dumps(result, allow_nan=False), flush=True)

    for (a, b), rows in pooled.items():
        tv = np.concatenate(rows)
        print(
            json.dumps(
                dict(
                    corpus="technical",
                    a=a,
                    b=b,
                    rows=len(tv),
                    mean_tv=tv.mean(),
                    p95_tv=np.percentile(tv, 95),
                    p99_tv=np.percentile(tv, 99),
                    max_tv=tv.max(),
                ),
                allow_nan=False,
            )
        )
