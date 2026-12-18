"""Full, short Code passes. Use resident/code.py's environment and trace ABI."""

import fcntl
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import code as bench

work = Path(sys.argv[1]).resolve()
bench.MODES["adaptive"] = {"ADAPTIVE": "1"}
args = SimpleNamespace(model=bench.MODEL, binary=bench.ROOT / "build/splash")


def capture():
    ids = bench.code_ids(args.model)[:33]
    (work / "ids.json").write_text(json.dumps({"code": ids}))
    (work / "ids").write_text(" ".join(map(str, ids)))
    with open("/tmp/splash-m5-gpu.lock", "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for mode in ("ordered", "fast", "adaptive"):
            with (work / f"{mode}.trace").open("wb") as stream:
                bench.run(args, ids, mode, trace=stream)
        for trial in range(3):
            modes = ["adaptive", "ordered", "fast"]
            for mode in modes[trial:] + modes[:trial]:
                time.sleep(2)
                seconds, tokens = bench.run(args, ids, mode)
                bench.log(
                    mode=mode, trial=trial, prefill_ms=1000 * seconds, tokens=tokens
                )
        # Exercise single-row dispatch and a partial final window.
        with (work / "tail.trace").open("wb") as stream:
            bench.run(args, ids, "adaptive", trace=stream, window=8)
        bench.compare(
            work / "adaptive.trace", work / "tail.trace", ids, "8+8+8+8+1", exact=True
        )


def metrics():
    ids = json.loads((work / "ids.json").read_text())["code"]
    with np.load(work / "high.npz") as oracle:
        high = oracle["logits"].reshape(len(ids), -1).astype(float)
    logits = {"torch_fp32": high}
    with np.load(work / "dots.npz") as oracle:
        logits["torch_fp64_dots"] = oracle["logits"].reshape(len(ids), -1).astype(float)
    for mode in ("ordered", "fast", "adaptive"):
        trace = work / f"{mode}.trace"
        a = np.memmap(trace, "<f4", "r").reshape(-1, bench.WIDTH)[: len(ids)]
        assert len(a) == len(ids) and np.isfinite(a).all()
        logits[mode] = a[:, -bench.VOCAB :].astype(float)
        bench.compare_oracle(work / "high.npz", trace, mode)
    logits["mlx"] = (
        np.fromfile(work / "code-mlx.logits", "<f4").reshape(high.shape).astype(float)
    )

    def prob(x):
        z = np.exp(x - x.max(axis=1, keepdims=True))
        return z / z.sum(axis=1, keepdims=True)

    for ref in ("torch_fp32", "torch_fp64_dots", "adaptive"):
        x = logits[ref]
        for mode, y in logits.items():
            if mode == ref:
                continue
            tv = np.abs(prob(x) - prob(y)).sum(1) / 2
            bench.log(
                reference=ref,
                mode=mode,
                rows=len(ids),
                mean_tv=tv.mean(),
                max_tv=tv.max(),
                logit_rmse=np.sqrt(np.mean((x - y) ** 2)),
                matches=int((x.argmax(1) == y.argmax(1)).sum()),
            )


if __name__ == "__main__":
    {"capture": capture, "metrics": metrics}[sys.argv[2]]()
