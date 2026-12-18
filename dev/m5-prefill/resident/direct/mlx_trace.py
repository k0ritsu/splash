"""One process per MLX gather backend. Save actual routes, residuals and full logits."""

import fcntl
import json
import os
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import mlx_ops as ops


def run(work, variant):
    import mlx.core as mx
    import mlx_lm
    import numpy as np
    from ml5 import gdp, moe
    from mlx_lm.models.switch_layers import QuantizedSwitchLinear

    MODEL = Path.home() / "Documents/Strata/Models/NemoChonk-Nano"

    if variant == "omlx":
        from omlx.patches.m5_gather_qmm import apply_m5_gather_qmm_workaround

        apply_m5_gather_qmm_workaround()
    assert bool(getattr(mx.gather_qmm, "_omlx_m5_reroute", False)) == (
        variant == "omlx"
    )
    params = json.loads((MODEL / "params.json").read_text())
    net = ops.load(MODEL, params)
    mx.clear_cache()
    cases = json.loads((work / "ids.json").read_text())
    print(
        json.dumps(
            dict(
                backend=variant,
                mlx=mx.__version__,
                mlx_lm=mlx_lm.__version__,
                wy=gdp._use_wy(1, len(next(iter(cases.values()))), 24, 128, 64),
                revision=ops.NEWER,
            )
        ),
        flush=True,
    )
    for name, ids in cases.items():
        prefix = work / f"{name}-{variant}"
        inputs = mx.array([ids], dtype=mx.int32)
        routes, states = [], []

        def observe(fn, dest):
            def wrapped(*args, **kw):
                result = fn(*args, **kw)
                dest.append(result)
                return result

            return wrapped

        cls = moe.MistralLatentMoE
        original = gdp._use_wy
        calls = []

        def select(*args):
            enabled = original(*args)
            assert enabled
            calls.append(enabled)
            return not (variant == "gdp1" and len(calls) == 1)

        linear = QuantizedSwitchLinear.__call__
        w2_calls = []
        local = {}

        def switch(mod, x, indices, sorted_indices=False):
            if mod.input_dims == 4096 and mod.output_dims == 768:
                assert sorted_indices
                w2_calls.append(True)
                if variant == "w21" and len(w2_calls) == 1:
                    base = linear(mod, x, indices, sorted_indices=True)
                    alt = linear(mod, x, indices, sorted_indices=False)
                    local["changed"] = mx.sum(base != alt)
                    local["max_abs"] = mx.max(mx.abs(base - alt))
                    local["size"] = base.size
                    return alt
            return linear(mod, x, indices, sorted_indices=sorted_indices)

        with (
            patch.object(QuantizedSwitchLinear, "__call__", switch),
            patch.object(gdp, "_use_wy", select),
            patch.object(cls, "_route", observe(cls._route, routes)),
            patch.object(moe, "wide_write", observe(moe.wide_write, states)),
        ):
            h = net.model(inputs, cache=net.make_cache())
            logits = net._project_logits(h)
            mx.eval(logits, routes, states)
        assert len(calls) == 32 and len(w2_calls) == 28
        if local:
            print(
                json.dumps(
                    dict(
                        corpus=name,
                        first_w2_changed=int(local["changed"].item()),
                        size=local["size"],
                        max_abs=local["max_abs"].item(),
                    )
                ),
                flush=True,
            )
        assert len(routes) == 28 and len(states) == 72
        assert logits.shape == (1, len(ids), 262144)
        with prefix.with_suffix(".routes").open("wb") as stream:
            for inds, weights in routes:
                np.asarray(inds.astype(mx.uint32)).tofile(stream)
                np.asarray(weights.astype(mx.float32)).tofile(stream)
        with prefix.with_suffix(".layers").open("wb") as stream:
            for layer in states:
                assert layer.shape == (1, len(ids), 3, 3072)
                np.asarray(layer.astype(mx.float32)).tofile(stream)
        scores = np.asarray(logits.astype(mx.float32))
        assert np.isfinite(scores).all()
        scores.tofile(prefix.with_suffix(".logits"))
        print(
            json.dumps(
                dict(
                    corpus=name,
                    dtype=str(logits.dtype),
                    last=int(scores[0, -1].argmax()),
                )
            ),
            flush=True,
        )
        del scores, logits, h, states, routes
        mx.clear_cache()


if __name__ == "__main__":
    if Path(sys.executable).resolve() != ops.PYTHON.resolve():
        os.execv(ops.PYTHON, [str(ops.PYTHON), "-B", "-P", *sys.argv])
    sys.path[:0] = [str(ops.APP), str(ops.SITE)]
    work = Path(sys.argv[1]).resolve()
    with (
        tempfile.TemporaryDirectory() as tmp,
        open("/tmp/splash-m5-gpu.lock", "a") as lock,
    ):
        ops.prepare(
            Path(tmp), False, work / "source" if (work / "source").exists() else None
        )
        sys.path.insert(0, tmp)
        fcntl.flock(lock, fcntl.LOCK_EX)
        run(work, sys.argv[2])
