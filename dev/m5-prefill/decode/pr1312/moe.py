"""Arithmetic differences in a single routed layer. Imports probe.py and also takes a reference NPZ."""

from probe import compare, nr, r, streams, torch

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
    scores = logits.sigmoid().gather(1, ids)
    denominator = scores.sum(1, keepdim=True)
    factors = scores / denominator * 3.16
    compare("router normalize PR", factors, scores * 3.16 / denominator)
    z = r.linear(x, "routed_expert_down_proj")
    out = torch.empty((3, 10, 768))
    for eid in ids.unique().tolist():
        rows, slots = torch.where(ids == eid)
        out[rows, slots] = r.mlp(z[rows], f"experts.{eid}")

    def combine(order):
        y = torch.zeros_like(z)
        row = torch.arange(3)
        for col in order.T:
            y += out[row, col] * factors[row, col, None]
        return y

    sorted_ids = combine(ids.argsort(1))
    by_slot = combine(torch.arange(10).expand(3, -1))
    compare("CPU reference FP32 order", by_slot, sorted_ids)
    compare("CPU reference BF16 order", r.cast(by_slot), r.cast(sorted_ids))
    normed = r.norm(r.cast(by_slot), "routed_expert_norm.weight")
    routed = r.linear(normed, "routed_expert_up_proj")
    a = r.read(streams, "attention_connection.reader", "attention_norm")
    mix = r.attention(a, "layer.5")
    streams = r.write(streams, mix, "attention_connection.writer")
    b = r.read(streams, "ffn_connection.reader", "ffn_norm")
    shared = r.mlp(b, "shared_experts")
    combined = routed + shared
    compare(
        "BF16 before wide-write only",
        r.write(streams, combined, "ffn_connection.writer"),
        r.write(streams, r.cast(combined), "ffn_connection.writer"),
    )

# Quantize only K/V, holding projections and the attention algorithm fixed.
import sys  # noqa: E402

import numpy as np  # noqa: E402

with r.mappings("layers.5."), np.load(sys.argv[3]) as trace:
    x = torch.from_numpy(trace["layer.5.input"])
    q = r.linear(x, "attention.wq").view(len(x), r.cfg["n_heads"], -1)
    k = r.linear(x, "attention.wk")
    v = r.linear(x, "attention.wv")

    def context(k, v):
        scores = q @ k.T / q.size(-1) ** 0.5
        scores.masked_fill_(
            torch.ones(len(x), len(x), dtype=torch.bool).triu(1)[:, None, :], -torch.inf
        )
        p = (scores - scores.amax(-1, keepdim=True)).exp()
        return r.cast((r.cast(p) @ v) / p.sum(-1, keepdim=True)).flatten(1)

    k8, v8 = [nr.fp8(t, block=128) for t in (k, v)]
    a = context(k8, v8)
    assert torch.equal(a, torch.from_numpy(trace["layer.5.context"]))
    compare("KV decoded BF16 storage", a, context(r.cast(k8), r.cast(v8)))
    compare("KV without FP8", a, context(k, v))
