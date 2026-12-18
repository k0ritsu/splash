"""Run with the oMLX interpreter. Arguments are a work directory and pinned sources."""

import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "resident"))
import mlx_ops as ops

sys.path.pop(0)
work = Path(sys.argv[1])
with TemporaryDirectory() as tmp:
    ops.prepare(Path(tmp), False, Path(sys.argv[2]))
    sys.path[:0] = [tmp, str(ops.APP), str(ops.SITE)]
    import mlx.core as mx
    import mlx_lm  # noqa: F401
    import numpy as np
    from omlx.patches.m5_gather_qmm import apply_m5_gather_qmm_workaround

    apply_m5_gather_qmm_workaround()
    assert getattr(mx.gather_qmm, "_omlx_m5_reroute", False)
    model = Path.home() / "Documents/Strata/Models/NemoChonk-Nano"
    net = ops.load(model, json.loads((model / "params.json").read_text()))
    cache = net.make_cache()
    ids = list(map(int, (work / "32768").read_text().split()))
    for start, end in [(0, 2048), (2048, 2560)]:
        hidden = net.model(mx.array([ids[start:end]], dtype=mx.int32), cache=cache)
        mx.eval(hidden, [c.state for c in cache])
    logits = net._project_logits(hidden).astype(mx.float32)
    assert logits.shape == (1, 512, 262144)
    np.asarray(logits).tofile(work / "mlx.f32")
