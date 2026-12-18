"""Measure how a single kernel substitution propagates through MLX residuals."""

import json
import sys
from pathlib import Path

import numpy as np
from measure import BACKENDS, trace


def main(work):
    for case in json.loads((work / "ids.json").read_text()):
        base = trace(work / f"{case}-mlx")[1]
        for mode in ("w21", "gdp1"):
            alt = trace(work / f"{case}-{mode}")[1]
            changed, rows, relative = [], [], []
            for layer in range(base.shape[1]):
                a, b = base[:, layer], alt[:, layer]
                delta = a - b
                changed.append(int(np.count_nonzero(delta)))
                rows.append(int(np.count_nonzero(np.any(delta != 0, axis=1))))
                relative.append(
                    float(
                        np.sqrt(
                            np.sum(delta * delta, dtype=float)
                            / np.sum(a * a, dtype=float)
                        )
                    )
                )
            if mode == "w21":
                assert not any(changed[:6])
            print(
                json.dumps(
                    dict(
                        corpus=case,
                        variant=mode,
                        changed=changed,
                        rows=rows,
                        relative_l2=relative,
                    )
                ),
                flush=True,
            )


def positions(work):
    cases = {"prose_en": [904, 273, 566], "tools": [470, 899], "novel_en": [573, 639]}
    for case, rows in cases.items():
        for r in rows:
            p = {}
            for key in BACKENDS:
                v = trace(work / f"{case}-{key}")[0][r].astype(float)
                q = np.exp(v - v.max())
                p[key] = q / q.sum()
            ids = sorted(set(int(x.argmax()) for x in p.values()))
            print(
                json.dumps(
                    dict(
                        corpus=case,
                        row=r,
                        ids=ids,
                        probabilities={k: x[ids].tolist() for k, x in p.items()},
                    )
                )
            )


if __name__ == "__main__":
    (positions if "--positions" in sys.argv else main)(Path(sys.argv[1]))
