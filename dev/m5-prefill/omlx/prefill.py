"""Direct prefill with the public oMLX language trunk, no serving stack."""

import fcntl
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

work = Path(sys.argv[1])
root = Path(__file__).resolve().parents[3]
model = (
    Path(sys.argv[2])
    if len(sys.argv) > 2
    else Path.home() / "Documents/Strata/Models/NemoChonk-Nano"
)
lock = open("/tmp/splash-m5-gpu.lock", "w")
fcntl.flock(lock, fcntl.LOCK_EX)

# Isolate text prefill. Resolve optional indexer kernels from the installed bundle.
for name in ("language", "sparse_mqa", "oq", "moe", "gdp"):
    p = work / "ml5" / (name + ".py")
    s = p.read_text()
    if name == "language":
        s = s.split("    def mtp_forward(")[0]
    if name == "oq":
        s = s.split("def write_sidecars(")[0]
    s = s.replace("from ...custom_kernels.", "from omlx.custom_kernels.").replace(
        "from ..glm_moe_dsa.", "from omlx.patches.glm_moe_dsa."
    )
    for helper in ("m5_gather_qmm", "moe_routes"):
        s = s.replace(f"from ..{helper} ", f"from omlx.patches.{helper} ")
    s = s.replace(
        "from .. import qwen35_verify_qmm", "from omlx.patches import qwen35_verify_qmm"
    )
    s = re.sub(
        r"^from (mlx_vlm|transformers|\.\.|\.mtp |\.processing ).*$", "", s, flags=re.M
    )
    p.write_text("from __future__ import annotations\n" + s)

sys.path.insert(0, str(work))
import mlx.core as mx  # noqa: E402
import mlx.nn as nn  # noqa: E402
import mlx_lm  # noqa: E402
from ml5 import config, language, moe, oq  # noqa: E402


def load():
    params = json.loads((model / "params.json").read_text())
    cfg = config.ModelConfig.from_mistral_params(params)
    net = language.LanguageModel(cfg.text_config)
    net.eval()
    blocks = config.blocks_of_sublayers(params["hybrid_layer_pattern"])
    nn.quantize(
        net,
        group_size=32,
        bits=4,
        mode="mxfp4",
        class_predicate=lambda path, mod: ".switch_mlp." in path,
    )
    src = {}
    for f in sorted(model.glob("consolidated-*.safetensors")):
        for name, value in mx.load(str(f)).items():
            if name.startswith(
                (
                    "layers.",
                    "tok_embeddings.",
                    "norm.",
                    "wide_residual_readout.",
                    "output.",
                )
            ):
                src[name] = value
    weights = {}
    for i, kind in enumerate(params["hybrid_layer_pattern"]):
        if kind != "E":
            continue
        for w in ("w1", "w2"):
            prefix = f"model.layers.{blocks[i]}.mlp.switch_mlp.{w}"
            for suffix, dest in [("weight", "weight"), ("weight_scale", "scales")]:
                values = [
                    src.pop(f"layers.{i - 1}.experts.{j}.{w}.{suffix}")
                    for j in range(512)
                ]
                stacked = mx.stack(values)
                if dest == "weight":
                    stacked = stacked.view(mx.uint32)
                mx.eval(stacked)
                weights[prefix + "." + dest] = stacked
    other = oq.sanitizer(cfg.to_dict(), text_only=True)(src)
    weights.update({k.removeprefix("language_model."): v for k, v in other.items()})
    net.load_weights(list(weights.items()), strict=True)
    mx.eval(net.parameters())
    return net


def log(**fields):
    print(json.dumps(fields), flush=True)


def evaluate(step, mode, run):
    cache = net.make_cache()
    mx.synchronize()
    start = time.perf_counter()
    for pos in range(0, len(ids), step):
        h = net.model(tokens[:, pos : pos + step], cache=cache)
        if pos + step < len(ids):
            mx.eval(h, [c.state for c in cache])
    logits = net._project_logits(h[:, -1:])
    token = mx.argmax(logits, axis=-1)
    mx.eval(token, [c.state for c in cache])
    elapsed = time.perf_counter() - start
    assert mx.all(mx.isfinite(logits)).item()
    log(
        engine="mlx",
        length=len(ids),
        step=step,
        mode=mode,
        run=run,
        seconds=elapsed,
        tps=len(ids) / elapsed,
        token=token.item(),
        peak_gb=mx.get_peak_memory() / 1e9,
    )


repeat = os.getenv("M5_PROMPT") == "repeat"
if repeat:
    ids = ([1] + [2599, 9056, 1398, 10188, 1460] * 205)[:1024]
else:
    corpus = Path(
        "/Applications/oMLX.app/Contents/Resources/omlx/admin/bench_corpora/code_python.txt"
    )
    text = "BENCH-2eccef7394ae41ba82775ccdf87394b3 " + corpus.read_text()[:32000]
    # Run the existing Tekken codec outside the bundle's Python environment.
    command = [
        "uv",
        "run",
        root / "server/nemochonk_tokenizer.py",
        "--model",
        model,
        "encode",
        "--bos",
    ]
    full = json.loads(
        subprocess.check_output(
            command,
            input=text,
            text=True,
            env={k: v for k, v in os.environ.items() if k != "PYTHONPATH"},
        )
    )[:4096]
    assert len(full) == 4096
    ids = full[:1024]
    log(
        code_sha256=hashlib.sha256(corpus.read_bytes()).hexdigest(),
        ids_sha256=hashlib.sha256(json.dumps(full).encode()).hexdigest(),
    )
log(
    device=mx.device_info(),
    mlx=mx.__version__,
    mlx_lm=mlx_lm.__version__,
    tokens=len(ids),
)
newer = os.getenv("M5_NEWER") == "1"
for i in range(0 if newer else 3):
    p = subprocess.run(
        [root / "build/splash", "generate-native", model, "1", "262143"],
        input=" ".join(map(str, ids)),
        text=True,
        capture_output=True,
        check=True,
        env=dict(os.environ, SPLASH_NANO_PROFILE="1", SPLASH_NANO_RESIDENT="1"),
    )
    seconds = float(re.search(r"resident setup=\S+ prefill=(\S+)", p.stderr)[1])
    log(
        engine="Splash",
        step=8,
        run=i,
        seconds=seconds,
        tps=len(ids) / seconds,
        token=int(p.stdout.strip()),
    )
net = load()
mx.clear_cache()
tokens = mx.array([ids], dtype=mx.int32)
mx.eval(tokens)
log(active_gb=mx.get_active_memory() / 1e9)
if newer and os.getenv("M5_AB") == "1":
    from ml5 import gdp
    from omlx.patches.m5_gather_qmm import apply_m5_gather_qmm_workaround

    stock = mx.gather_qmm
    if not apply_m5_gather_qmm_workaround():
        raise RuntimeError("oMLX gather workaround unavailable")
    custom = mx.gather_qmm
    if os.getenv("M5_CODE_ONLY") == "1":
        if repeat or len(ids) != 1024 or custom is stock:
            raise RuntimeError(
                "expected Code-1024 and two distinct gather implementations"
            )
        for run in range(3):
            modes = [("stock", stock), ("custom", custom)]
            if run % 2:
                modes.reverse()
            for variant, gather in modes:
                mx.gather_qmm = gather
                for i in range(-2, 9):
                    if os.getenv("M5_CONTINUOUS") != "1":
                        time.sleep(1.25)
                    evaluate(1024, variant, f"{run}/{i}")
            if run < 2:
                time.sleep(10)
        sys.exit(0)
    wy = gdp._use_wy
    assert wy(1, 1024, 24, 128, 64)
    for length in (1024, 4096):
        ids = full[:length]
        tokens = mx.array([ids], dtype=mx.int32)
        mx.eval(tokens)
        for i in ("warmup", 0, 1, 2):
            modes = ["stock", "custom", "old_gdp"]
            if i == 1:
                modes.reverse()
            for variant in modes:
                mx.gather_qmm = stock if variant == "stock" else custom
                gdp._use_wy = (lambda *args: False) if variant == "old_gdp" else wy
                evaluate(length, variant, i)
    sys.exit(0)

if newer:
    from ml5 import sparse_mqa_nax

    supports = sparse_mqa_nax.supports
    for length in (1024, 4096):
        ids = full[:length]
        tokens = mx.array([ids], dtype=mx.int32)
        mx.eval(tokens)
        for i in ("warmup", 0, 1, 2):
            evaluate(length, "newer", i)
    sparse_mqa_nax.supports = lambda *a, **kw: False
    for i in ("warmup", 0, 1, 2):
        evaluate(4096, "fallback", i)
    sparse_mqa_nax.supports = supports
    for i in range(3):
        evaluate(4096, "recheck", i)
    sys.exit(0)

evaluate(1024, "sorted", "warmup")
for i in range(3):
    for step in [1024, 256, 64, 8] if i != 1 else [8, 64, 256, 1024]:
        evaluate(step, "sorted", i)


# Same MLX operations and weights. Change only expert ordering.
def unsorted(self, x, indices):
    x = mx.expand_dims(x, (-2, -3))
    h = moe.clamped_relu2(self.w1(x, indices), self.clamp_scale)
    return self.w2(h, indices).squeeze(-2)


original = moe.SwitchClampedReLU2MLP.__call__
moe.SwitchClampedReLU2MLP.__call__ = unsorted
for i in ("warmup", 0, 1, 2):
    evaluate(1024, "unsorted", i)

if not repeat:
    moe.SwitchClampedReLU2MLP.__call__ = original
    gather = mx.gather_qmm

    def no_hint(*args, **kwargs):
        kwargs["sorted_indices"] = False
        return gather(*args, **kwargs)

    mx.gather_qmm = no_hint
    for i in ("warmup", 0, 1, 2):
        evaluate(1024, "sorted_no_hint", i)
    mx.gather_qmm = gather
    for i in range(3):
        for step in (204, 205, 1024):
            evaluate(step, "threshold", i)
    # Independent reference only, with the original oMLX attention defaults.
    ids = full
    tokens = mx.array([ids], dtype=mx.int32)
    mx.eval(tokens)
    for i in ("warmup", 0, 1, 2):
        evaluate(4096, "sorted", i)
