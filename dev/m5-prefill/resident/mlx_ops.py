"""Replay Nano prefill operations on their actual Code-1024 inputs, across all blocks.

    python3 dev/m5-prefill/resident/mlx_ops.py --variant custom --runs 5

Uses oMLX.app's Python and the same pinned language trunk and weights as ../omlx.
Variants: original (#6567), stock (#6593), custom (#6593 with the M5 wrapper).
One JSON line per operation, with wall times for all calls batched into one eval.
Inclusive groups overlap their components. Neither these times nor the isolated
components sum to whole-model latency. --check never imports MLX.
"""

import argparse
import fcntl
import hashlib
import json
import os
import re
import runpy
import statistics
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from contextlib import ExitStack
from functools import partial
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
BENCH = HERE.parent / "omlx"
APP = Path("/Applications/oMLX.app/Contents/Resources")
PYTHON = APP / "Python/cpython-3.11/bin/python3"
SITE = APP / "Python/framework-mlx-base/lib/python3.11/site-packages"
ORIGINAL = "onthehub97/omlx/e8041afff60db499897d6da6e7f5ee1e45b78afe"
NEWER = "jundot/omlx/03e754ba65a499ff12a074584a6e619d9dbabbc2"


def prepare(work, original, source):
    """Adapt the verified sources for text-only import, as in ../omlx/prefill.py."""
    manifest = BENCH / ("sources.sha256" if original else "newer.sha256")
    revision = ORIGINAL if original else NEWER
    package = work / "ml5"
    package.mkdir()
    for line in manifest.read_text().splitlines():
        digest, name = line.split()
        if source:
            data = (source / name).read_bytes()
        else:
            url = f"https://raw.githubusercontent.com/{revision}/omlx/patches/mistral_large5/{name}"
            data = subprocess.check_output(["curl", "-fsSL", "--retry", "3", url])
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"Unexpected SHA-256 for {name} ({manifest.name})")
        s = data.decode()
        if name == "language.py":
            s = s.split("    def mtp_forward(")[0]
        if name == "oq.py":
            s = s.split("def write_sidecars(")[0]
        s = s.replace("from ...custom_kernels.", "from omlx.custom_kernels.")
        s = re.sub(
            r"^from \.\.(glm_moe_dsa\.|m5_gather_qmm |moe_routes )",
            r"from omlx.patches.\1",
            s,
            flags=re.M,
        )
        s = s.replace(
            "from .. import qwen35_verify_qmm",
            "from omlx.patches import qwen35_verify_qmm",
        )
        s = re.sub(
            r"^from (mlx_vlm|transformers|\.\.|\.mtp |\.processing ).*$",
            "",
            s,
            flags=re.M,
        )
        s = "from __future__ import annotations\n" + s
        compile(s, name, "exec")
        (package / name).write_text(s)
    return revision


def load(model, params):
    import mlx.core as mx
    import mlx.nn as nn
    from ml5 import config, language, oq

    cfg = config.ModelConfig.from_mistral_params(params)
    net = language.LanguageModel(cfg.text_config)
    net.eval()
    nn.quantize(
        net,
        group_size=32,
        bits=4,
        mode="mxfp4",
        class_predicate=lambda path, mod: ".switch_mlp." in path,
    )
    prefixes = (
        "layers.",
        "tok_embeddings.",
        "norm.",
        "wide_residual_readout.",
        "output.",
    )
    src = {
        k: v
        for shard in sorted(model.glob("consolidated-*.safetensors"))
        for k, v in mx.load(str(shard)).items()
        if k.startswith(prefixes)
    }
    pattern = params["hybrid_layer_pattern"]
    blocks = config.blocks_of_sublayers(pattern)
    weights = {}
    for i, kind in enumerate(pattern):
        if kind != "E":
            continue
        for w in ("w1", "w2"):
            prefix = f"model.layers.{blocks[i]}.mlp.switch_mlp.{w}"
            for suffix, dest in (("weight", "weight"), ("weight_scale", "scales")):
                values = [
                    src.pop(f"layers.{i - 1}.experts.{j}.{w}.{suffix}")
                    for j in range(params["moe"]["num_experts"])
                ]
                stacked = mx.stack(values)
                if dest == "weight":
                    stacked = stacked.view(mx.uint32)
                mx.eval(stacked)
                weights[f"{prefix}.{dest}"] = stacked
    other = oq.sanitizer(cfg.to_dict(), text_only=True)(src)
    weights.update({k.removeprefix("language_model."): v for k, v in other.items()})
    net.load_weights(list(weights.items()), strict=True)
    mx.eval(net.parameters())
    return net


def capture(net, prefill, variant):
    """Retain the operands, never the outputs or mutable cache objects, for replay."""
    import mlx.core as mx
    import mlx.nn as nn
    from ml5 import gdp, language, moe
    from mlx_lm.models.switch_layers import QuantizedSwitchLinear

    names = {id(mod): name for name, mod in net.named_modules()}
    groups = defaultdict(list)
    shapes = {}

    def linear(mod, x):
        path = names[id(mod)]
        # At T <= topk only the indexer's cached keys are live.
        if ".indexer." in path and not path.endswith(".wk"):
            return None
        name = path.split(".")[-1]
        if name in ("w1", "w2"):
            name = ("shared" if "shared_experts" in path else "ffn") + "." + name
        return f"dense.{name}.{mod.weight.shape[1]}x{mod.weight.shape[0]}"

    def record(owner, attr, label):
        fn = getattr(owner, attr)

        def wrapped(*args, **kwargs):
            result = fn(*args, **kwargs)
            if result is not None:
                key = label(*args, **kwargs) if callable(label) else label
                if key:
                    groups[key].append(partial(fn, *args, **kwargs))
                    if key not in shapes:
                        shapes[key] = [
                            [list(x.shape), str(x.dtype)]
                            for x in (*args, *kwargs.values())
                            if isinstance(x, mx.array)
                        ]
            return result

        stack.enter_context(patch.object(owner, attr, wrapped))

    with ExitStack() as stack:
        record(nn.Linear, "__call__", linear)
        record(nn.Conv1d, "__call__", "gdp.conv1d")
        record(gdp, "gdp_recurrence", "gdp.recurrence")
        record(gdp.RMSNormGated, "__call__", "gdp.gated_norm")
        record(mx.fast, "scaled_dot_product_attention", "attention.sdpa")
        record(moe, "wide_read_rms_norm", "wide.read_norm")
        record(language, "wide_read2_rms_norm", "wide.read2_norm")
        record(moe, "wide_write", "wide.write")
        record(moe.MistralLatentMoE, "_route", "inclusive.route_with_gate")
        record(moe.SwitchClampedReLU2MLP, "__call__", "inclusive.switch_mlp")
        record(moe, "clamped_relu2", lambda x, scale: f"activation.{x.size}")
        record(
            QuantizedSwitchLinear,
            "__call__",
            lambda mod, *a, **kw: "grouped." + names[id(mod)].split(".")[-1],
        )
        if variant != "original":
            record(moe, "sorted_gather_qmm_rows", "grouped.w1_rows")
            record(moe, "sort_routes", "grouped.sort_routes")
            record(gdp, "_gdp_gates", "gdp.gates")
        else:
            record(moe, "_gather_sort", "grouped.sort_and_gather")
        token, logits, states = prefill()
        mx.eval(token, states)
        if token.item() != 9178 or not mx.all(mx.isfinite(logits)).item():
            raise ValueError(f"Code reference failed: token {token.item()}")

    # The initial forward forces all live operands. Evaluate explicitly as well
    # for lazy views that have no consumers on a particular implementation.
    for calls in groups.values():
        mx.eval(
            [
                x
                for call in calls
                for x in (*call.args, *call.keywords.values())
                if isinstance(x, mx.array)
            ]
        )
    return groups, shapes


def measure(mx, log, name, calls, shapes, runs):
    times = []
    for i in range(runs + 1):
        mx.synchronize()
        start = time.perf_counter_ns()
        results = [call() for call in calls]
        mx.eval(results)
        elapsed = (time.perf_counter_ns() - start) / 1e6
        if i:
            times.append(elapsed)
        del results
    log(
        op=name,
        calls=len(calls),
        inputs=shapes,
        ms=times,
        median_ms=statistics.median(times),
        per_call_ms=statistics.median(times) / len(calls),
    )


def benchmark(args, params, ids, log):
    import mlx.core as mx
    import mlx_lm
    from ml5 import gdp

    if args.variant == "custom":
        from omlx.patches.m5_gather_qmm import apply_m5_gather_qmm_workaround

        apply_m5_gather_qmm_workaround()
    if bool(getattr(mx.gather_qmm, "_omlx_m5_reroute", False)) != (
        args.variant == "custom"
    ):
        raise RuntimeError("Unexpected M5 gather configuration")
    wy = args.variant != "original" and gdp._use_wy(1, 1024, 24, 128, 64)
    log(
        device=mx.device_info(),
        mlx=mx.__version__,
        mlx_lm=mlx_lm.__version__,
        gdp_wy=wy,
    )
    net = load(args.model, params)
    mx.clear_cache()
    tokens = mx.array([ids], dtype=mx.int32)
    mx.eval(tokens)

    def prefill():
        cache = net.make_cache()
        h = net.model(tokens, cache=cache)
        logits = net._project_logits(h[:, -1:])
        return mx.argmax(logits, axis=-1), logits, [c.state for c in cache]

    groups, shapes = capture(net, prefill, args.variant)
    pattern = params["hybrid_layer_pattern"]
    w1 = "grouped.w1_rows" if args.variant == "custom" else "grouped.w1"
    for op, symbol in [
        (w1, "E"),
        ("grouped.w2", "E"),
        ("gdp.recurrence", "M"),
        ("attention.sdpa", "*"),
    ]:
        if len(groups[op]) != pattern.count(symbol):
            raise RuntimeError(f"Unexpected dispatch count for {op}: {len(groups[op])}")
    log(token=9178, active_gb=mx.get_active_memory() / 1e9)
    measure(mx, log, "inclusive.prefill", [prefill], [list(tokens.shape)], args.runs)
    for name in sorted(groups):
        measure(mx, log, name, groups.pop(name), shapes[name], args.runs)
    log(peak_gb=mx.get_peak_memory() / 1e9)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--variant", choices=("custom", "stock", "original"), default="custom"
    )
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument(
        "--model",
        type=Path,
        default=Path.home() / "Documents/Strata/Models/NemoChonk-Nano",
    )
    parser.add_argument(
        "--source", type=Path, help="Local verified mistral_large5 source directory"
    )
    parser.add_argument(
        "--check", action="store_true", help="Verify inputs without importing MLX"
    )
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs must be positive")
    if Path(sys.executable).resolve() != PYTHON.resolve():
        os.execv(PYTHON, [str(PYTHON), "-B", "-P", *sys.argv])
    sys.dont_write_bytecode = True
    sys.path[:0] = [str(APP), str(SITE)]
    resident = runpy.run_path(str(HERE / "code.py"))
    log = partial(resident["log"], variant=args.variant, tokens=1024)
    params = json.loads((args.model / "params.json").read_text())
    if len(list(args.model.glob("consolidated-*.safetensors"))) != 4:
        raise ValueError("Expected the four Nano shards")
    ids = resident["code_ids"](args.model)[:1024]
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        revision = prepare(work, args.variant == "original", args.source)
        log(
            revision=revision,
            ids1024_sha256=hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
        )
        if args.check:
            return
        sys.path.insert(0, str(work))
        with open("/tmp/splash-m5-gpu.lock", "a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            benchmark(args, params, ids, log)


if __name__ == "__main__":
    main()
