"""CPU formula probes, not CUDA/Metal execution. Set PYTHONPATH to Splash root."""

import ast
import sys
from pathlib import Path
from types import SimpleNamespace

import dev.nemochonk_reference as nr
import torch
import torch.nn.functional as F

torch.set_num_threads(2)
torch.set_default_device("cpu")
src = Path(sys.argv[1]) / "vllm"
cfg = SimpleNamespace(model=Path(sys.argv[2]), fp32=False, no_fp8=False)
r = nr.Reference(cfg)
MXFP8_BLOCK_SIZE = 32
MXFP8_VALUE_DTYPE = torch.float8_e4m3fn


def extract(file, name):
    f = next(
        n
        for n in ast.walk(ast.parse((src / file).read_text()))
        if isinstance(n, ast.FunctionDef) and n.name == name
    )
    f.decorator_list = []
    exec("from __future__ import annotations\n" + ast.unparse(f), globals())


extract(
    "model_executor/layers/quantization/utils/mxfp8_utils.py",
    "_mxfp8_e4m3_quantize_torch",
)
extract("model_executor/layers/layernorm.py", "forward_static")
extract("models/mistral/mistral_large5/nvidia/moe.py", "clamped_relu2")


def mx(x):
    q, s = globals()["_mxfp8_e4m3_quantize_torch"](x.bfloat16())
    out = q.float() * torch.exp2(s.float() - 127).repeat_interleave(32, -1)
    assert torch.equal(out, nr.fp8(x))
    return out


def compare(name, a, b):
    d = (a.float() - b.float()).abs()
    print(
        name,
        int(d.count_nonzero()),
        "/",
        d.numel(),
        "max_abs",
        float(d.max()),
        "L2_rel",
        float(d.norm() / a.float().norm()),
    )


tokens = [1, 1000, 1234]
with r.mappings():
    streams = (
        r.tensor("tok_embeddings.weight")[tokens].float().unsqueeze(1).expand(-1, 3, -1)
    )
with r.mappings("layers.0."):
    x = r.read(streams, "attention_connection.reader", "attention_norm")
    orig = nr.delta_product

    def capture(*args):
        global raw
        raw = orig(*args)
        return raw

    nr.delta_product = capture
    r.gdp(x, "layer.0")
    nr.delta_product = orig
    gate = r.linear(x, "attention.wo_gate").view_as(raw)
    w = r.w("attention.o_norm.weight").view(24, 64)

    def norm(a):
        return r.norm(a, "attention.o_norm.weight")

    # Already grouped into 64-wide heads. Broadcast one weight row per head.
    ref = globals()["forward_static"](
        raw.bfloat16(),
        gate.bfloat16(),
        w,
        1e-5,
        torch.bfloat16,
        norm_before_gate=False,
        activation="silu",
    ).float()
    local = norm(r.cast(raw) * F.silu(gate))
    compare("GDP norm local", ref, local)
    pr = norm(raw * r.cast(F.silu(gate)))
    compare("GDP norm PR", ref, pr)
    compare(
        "GDP wo PR",
        r.linear(ref.flatten(1), "attention.wo"),
        r.linear(pr.flatten(1), "attention.wo"),
    )
# Use first real routed shortcut after the initial five sublayers.
for i, kind in enumerate(r.cfg["hybrid_layer_pattern"][:5]):
    with r.mappings(f"layers.{i}."):
        prefix = "attention" if kind == "M" else "ffn"
        x = r.read(streams, prefix + "_connection.reader", prefix + "_norm")
        delta = r.gdp(x, str(i)) if kind == "M" else r.mlp(x, "ffn.ffn")
        streams = r.write(streams, delta, prefix + "_connection.writer")
with r.mappings("layers.5."):
    x = r.read(streams, "shortcut_moe_reader", "shortcut_moe_pre_norm")
    logits = nr.project(x, r.w("gate.weight"))
    ids = (logits.sigmoid() + r.w("router_biases")).topk(10).indices
    z = r.linear(x, "routed_expert_down_proj")
    name = f"experts.{ids[0, 0].item()}."
    print("first expert", name)
    z = z[:1]

    def weight(part):
        return nr.unpack_expert(
            r.tensor(r.prefix + name + part + ".weight"),
            r.tensor(r.prefix + name + part + ".weight_scale"),
        )

    w1, w2 = weight("w1"), weight("w2")

    def linear(z, w):
        return r.cast(nr.project(z, w))

    compare("MoE W1 input", mx(z), z)
    a = linear(mx(z), w1)
    b = linear(z, w1)
    compare("MoE W1 output", a, b)
    h = globals()["clamped_relu2"](a.bfloat16(), 16.0).float()
    compare("MoE W2 input", mx(h), h)
    compare("MoE W2 output", linear(mx(h), w2), linear(h, w2))
    t = 16 * torch.tanh(a.relu() / 16)
    compare("MoE activation", h, r.cast(t.square()))
extract("models/mistral/mistral_large5/nvidia/wide_residual.py", "read")
with r.mappings():
    streams = (
        r.tensor("tok_embeddings.weight")[tokens].float().unsqueeze(1).expand(-1, 3, -1)
    )
with r.mappings("layers.0."):
    logit = r.w("attention_connection.reader.read_logit")
    reader = SimpleNamespace(num_residuals=3, read_logit=logit)
    official = globals()["read"](reader, streams.flatten(1).bfloat16()).float()
    local = r.cast((r.cast(logit.sigmoid())[None, :, None] * streams).sum(1))
    pr = r.cast((logit.sigmoid()[None, :, None] * streams).sum(1))
    print("read coeffs", logit.sigmoid().tolist(), r.cast(logit.sigmoid()).tolist())
    compare("first mix local", official, local)
    compare("first mix PR", official, pr)

    def norm(a):
        return r.norm(a, "attention_norm.weight")

    compare("first RMS PR", norm(official), norm(pr))
    compare(
        "first Wq PR",
        r.linear(norm(official), "attention.wq"),
        r.linear(norm(pr), "attention.wq"),
    )
    m = r.gdp(norm(official), "layer.0")
    ws = r.w("attention_connection.writer.write_logit").sigmoid() * 2
    keep = (
        1
        - (-r.w("attention_connection.writer.discount.retention_logit")).sigmoid() * 0.1
    )
    pr_stream = torch.addcmul(m[:, None, :] * ws[:, None], streams, keep[:, None])
    local_stream = r.write(streams, m, "attention_connection.writer")
    compare("first store PR", local_stream, pr_stream)
with r.mappings("layers.1."):
    factors = r.cast(r.w("ffn_connection.reader.read_logit").sigmoid())

    def nxt(s):
        return r.norm(r.cast(factors @ s), "ffn_norm.weight")

    compare("second reader PR store and FMA", nxt(local_stream), nxt(pr_stream))
    compare("second reader storage only", nxt(r.cast(pr_stream)), nxt(pr_stream))


# Pure MQA tiling: 33 valid keys. Only key 32 has a positive score.
# All V equal one except the last, which is minus one.
def tiled(scores, values, block):
    a, d = 0.0, 0.0
    m = torch.tensor(-torch.inf)
    for s, v in zip(scores.split(block), values.split(block)):
        new = max(m, s.max())
        p = torch.exp(s - new)
        a = a * torch.exp(m - new) + (r.cast(p) * v).sum()
        d = d * torch.exp(m - new) + p.sum()
        m = new
    return r.cast(a / d)


for i in range(1, 256):
    s = torch.zeros(33)
    s[-1] = i / 16
    v = torch.ones_like(s)
    v[-1] = -1
    a = tiled(s, v, 64)
    b = tiled(s, v, 32)
    if a != b:
        print("MQA 33 last score", float(s[-1]), "64:", float(a), "32:", float(b))
        break
# Hold the entire key bank, input and 4 head coefficients fixed, replace only the indexer query projection.
with r.mappings("layers.5.attention.indexer."):

    def ln(x, key):
        return r.cast(
            F.layer_norm(
                x, (x.shape[-1],), r.w(key + ".weight"), r.w(key + ".bias"), 1e-6
            )
        )

    def quant_head(x):
        amax = x.abs().amax(dim=-1, keepdim=True).clamp(min=1e-10)
        scale = torch.exp2(torch.ceil(torch.log2(amax / 448)))
        return (x / scale).to(torch.float8_e4m3fn).float() * scale

    x = r.cast(torch.randn(8192, 3072, generator=torch.Generator().manual_seed(7654)))
    raw_k = ln(r.cast(x @ r.w("wk.weight").T), "k_norm")
    k = quant_head(raw_k)
    q = ln(x[-1:], "q_input_norm")
    w = r.linear(x[-1:], "weights_proj") * (4 * 128) ** -0.5

    def score(y):
        return (w @ ((quant_head(y.view(4, 128)) @ k.T).relu())).flatten()

    a = score(r.linear(q, "wq_b"))
    raw_q = r.linear(q, "wq_b").view(4, 128)
    for label, qh, kh in [("K only", quant_head(raw_q), raw_k), ("Q+K", raw_q, raw_k)]:
        raw = (w @ (qh @ kh.T).relu()).flatten()
        compare("DSA without FP8 " + label, a, raw)
        ids = [
            set(torch.argsort(v, descending=True, stable=True)[:2048].tolist())
            for v in (a, raw)
        ]
        print("DSA overlap", label, len(ids[0] & ids[1]))
    b = score(r.cast(nr.project(q, r.w("wq_b.weight"))))
    compare("DSA score only WqB changed", a, b)
    ia, ib = (torch.argsort(s, descending=True, stable=True)[:2048] for s in (a, b))
    print(
        "DSA synthetic overlap",
        len(set(ia.tolist()) & set(ib.tolist())),
        "boundary",
        a[ia[-1]].item(),
        b[ib[-1]].item(),
    )
# A tiny KV vector (different scale floor from the indexer).
tiny = torch.tensor(2.0**-54)
for floor in (0.0, 1e-10):
    scale = torch.exp2(torch.ceil(torch.log2(tiny.clamp(min=floor) / 448)))
    print(
        "KV tiny floor",
        floor,
        "out",
        float((tiny / scale).to(torch.float8_e4m3fn).float() * scale),
    )
