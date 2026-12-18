"""Sorted MLX W2 on exactly the same BF16 X, MXFP4 weights and routes."""

import fcntl
import json
import os
import statistics
import sys
import time
from pathlib import Path

APP = Path("/Applications/oMLX.app/Contents/Resources")
PYTHON = APP / "Python/cpython-3.11/bin/python3"
SITE = APP / "Python/framework-mlx-base/lib/python3.11/site-packages"


def run(work):
    import mlx.core as mx
    import numpy as np

    ids = np.fromfile(work / "ids.bin", "<u4")
    order = np.argsort(ids, kind="stable")
    x = np.fromfile(work / "x2.bin", "<u2").reshape(-1, 1, 4096)
    w = np.memmap(work / "bank.bin", "u1", "r").reshape(512, -1)
    codes = mx.array(w[:, : 768 * 2048].copy().view("<u4").reshape(512, 768, 512))
    scales = mx.array(w[:, 768 * 2048 :].copy().reshape(512, 768, 128))
    inputs = mx.array(x[order]).view(mx.bfloat16)
    indices = mx.array(ids[order])
    mx.eval(codes, scales, inputs, indices)
    for mode in ("mlx", "omlx"):
        if mode == "omlx":
            from omlx.patches.m5_gather_qmm import apply_m5_gather_qmm_workaround

            assert apply_m5_gather_qmm_workaround()
        assert bool(getattr(mx.gather_qmm, "_omlx_m5_reroute", False)) == (
            mode == "omlx"
        )
        elapsed = []
        for i in range(17):
            start = time.perf_counter()
            y = mx.gather_qmm(
                inputs,
                codes,
                scales,
                rhs_indices=indices,
                transpose=True,
                group_size=32,
                bits=4,
                mode="mxfp4",
                sorted_indices=True,
            )
            mx.eval(y)
            elapsed.append((time.perf_counter() - start) * 1e6)
        result = np.asarray(y.astype(mx.float32)).reshape(-1, 768)[np.argsort(order)]
        assert result.shape == (10240, 768) and np.isfinite(result).all()
        result.tofile(work / f"{mode}.bin")
        print(
            json.dumps(
                dict(
                    mode=mode,
                    version=mx.__version__,
                    dtype=str(y.dtype),
                    median_us=statistics.median(elapsed[2:]),
                )
            )
        )


if __name__ == "__main__":
    if Path(sys.executable).resolve() != PYTHON.resolve():
        os.execv(PYTHON, [str(PYTHON), "-B", "-P", *sys.argv])
    sys.path[:0] = [str(APP), str(SITE)]
    with open("/tmp/splash-m5-gpu.lock", "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        run(Path(sys.argv[1]))
