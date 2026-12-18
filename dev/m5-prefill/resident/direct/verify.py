"""Cross-check observer outputs and require byte equality for both MLX backends."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from measure import N, trace


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify(work):
    results = [
        json.loads(line) for line in (work / "results.jsonl").read_text().splitlines()
    ]
    cases = json.loads((work / "ids.json").read_text())
    for case, ids in cases.items():
        assert len(ids) == N
        matching = [r for r in results if r["corpus"] == case]
        assert (
            matching[0]["ids_sha256"]
            == hashlib.sha256(json.dumps(ids).encode()).hexdigest()
        )
        assert len(matching) == 9
        hashes = {}
        for ext in ["routes", "layers", "logits"]:
            left, right = [
                digest(work / f"{case}-{mode}.{ext}") for mode in ("mlx", "omlx")
            ]
            assert left == right
            hashes[ext] = left
        print(json.dumps(dict(corpus=case, shared_mlx_omlx_sha256=hashes)), flush=True)
        for mode in ("ordered", "fast", "mlx", "omlx", "gdp1", "w21"):
            logits, layers = trace(work / f"{case}-{mode}")
            assert logits.shape[0] == N
            for i in range(0, N, 32):
                assert np.isfinite(layers[i : i + 32]).all()
    for file in ("quality", "prose"):
        reference = Path(__file__).resolve().parents[1] / "wy" / f"{file}.jsonl"
        for line in reference.read_text().splitlines():
            r = json.loads(line)
            if not r.get("mode", "").endswith("/fast"):
                continue
            name = r["mode"].split("/")[0]
            m = next(
                x
                for x in results
                if x["corpus"] == name and x.get("a") == "ordered" and x["b"] == "fast"
            )
            for k in ["peak", "top1_matches", "mean_tv", "p95_tv", "max_tv", "kl"]:
                assert (
                    abs(m[k] - r[{"peak": "max_tv_row", "kl": "mean_kl"}.get(k, k)])
                    < 1e-12
                )
            ppl = next(x["ppl"] for x in results if x["corpus"] == name and "ppl" in x)
            assert abs(ppl["ordered"] - r["reference_perplexity"]) < 1e-12
            assert abs(ppl["fast"] - r["perplexity"]) < 1e-12


if __name__ == "__main__":
    verify(Path(sys.argv[1]))
