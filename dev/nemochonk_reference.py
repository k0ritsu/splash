"""CPU oracle for short NemoChonk Nano text prefixes, independent of Splash.

    uv run --with torch --with numpy --with safetensors dev/nemochonk_reference.py \
        --tokens 1 1000 1234 --dump /tmp/nemochonk-ref.npz

Based on mistral/Mistral5-NemoChonk-Preview at 16916ca8d8, specifically
vllm/models/mistral/mistral_large5/nvidia/{model,gdp,wide_residual,sparse_mqa,
mlp,moe}.py and the vendored FLA fused recurrent kernel. This PyTorch
translation can differ from CUDA in FP32 reductions and rounding.
JSONL uses sublayer numbers from hybrid_layer_pattern. Each layer.N in the NPZ
is [tokens, streams, dim] after the write. Logits cover every token and word.
"""

import argparse
import json
import subprocess
from contextlib import ExitStack, contextmanager
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open


def fp8(x, scale=None, block=32):
    """E4M3 round-trip with stored weight scales or dynamic UE8M0 scales."""
    groups = x.unflatten(-1, (-1, block))
    if scale is None:
        amax = groups.abs().amax(-1)
        scale = (amax / 448).log2().ceil().exp2()
        scale = torch.where(amax == 0, 1.0, scale)
    scale = scale.unsqueeze(-1)
    q = (groups / scale).clamp_(-448, 448).to(torch.float8_e4m3fn)
    return (q.float() * scale).reshape_as(x)


# The low E2M1 nibble comes first in each checkpoint byte.
_E2M1 = [0, 0.5, 1, 1.5, 2, 3, 4, 6]
_CODES = torch.tensor(_E2M1 + [-v for v in _E2M1])
_PAIRS = torch.stack((_CODES.repeat(16), _CODES.repeat_interleave(16)), dim=1)


def unpack_expert(packed, scales):
    values = _PAIRS[packed.long()].view(*scales.shape, 32)
    return values.mul_((scales.float() - 127).exp2().unsqueeze(-1)).flatten(1)


def project(x, weight):
    # Keep the reduction order independent of prefix length and expert occupancy.
    return torch.stack([torch.mv(weight, row) for row in x])


def delta_product(q, k, v, log_decay, beta):
    """One decay per token, sequential rank-one corrections, then one read."""
    q = q * torch.rsqrt(q.square().sum(-1, keepdim=True) + 1e-6) / q.size(-1) ** 0.5
    k = k * torch.rsqrt(k.square().sum(-1, keepdim=True) + 1e-6)
    state = q.new_zeros(q.size(1), v.size(-1), q.size(-1))
    outputs = []
    for t in range(len(q)):
        state *= log_decay[t].exp()[:, None, None]
        for j in range(k.size(2)):
            key = k[t, :, j, None, :]
            delta = v[t, :, j] - (state * key).sum(-1)
            state += (delta * beta[t, :, j, None]).unsqueeze(-1) * key
        outputs.append((state * q[t, :, None, :]).sum(-1))
    return torch.stack(outputs)


class Reference:
    def __init__(self, args, dump=None):
        self.args = args
        self.cfg = json.loads((args.model / "params.json").read_text())
        index = args.model / "consolidated.safetensors.index.json"
        self.files = json.loads(index.read_text())["weight_map"]
        self.dump = dump

    def record(self, name, x):
        if self.dump is not None:
            with self.dump.open(name + ".npy", "w", force_zip64=True) as entry:
                np.save(entry, x.contiguous().numpy(), allow_pickle=False)
        return x

    @contextmanager
    def mappings(self, prefix=""):
        # Release safetensors mappings between sublayers, even across shards.
        with ExitStack() as self.stack:
            self.shards = {}
            self.prefix = prefix
            yield

    def tensor(self, name):
        filename = self.files[name]
        if filename not in self.shards:
            handle = safe_open(self.args.model / filename, framework="pt", device="cpu")
            self.shards[filename] = self.stack.enter_context(handle)
        return self.shards[filename].get_tensor(name)

    def w(self, name):
        return self.tensor(self.prefix + name).float()

    def cast(self, x):
        return x if self.args.fp32 else x.bfloat16().float()

    def linear(self, x, name):
        weight = self.tensor(self.prefix + name + ".weight")
        if weight.dtype == torch.uint8:
            weight = unpack_expert(
                weight, self.tensor(self.prefix + name + ".weight_scale")
            )
            if not self.args.no_fp8:
                x = fp8(x)
        elif (
            not self.args.no_fp8 and self.prefix + name + ".qscale_weight" in self.files
        ):
            weight = fp8(weight.float(), self.w(name + ".qscale_weight"))
            x = fp8(x)
        return self.cast(project(x, weight.float()))

    def norm(self, x, weight):
        inv = torch.rsqrt(x.square().mean(-1, keepdim=True) + self.cfg["norm_eps"])
        return self.cast(x * inv * self.w(weight).reshape(x.shape[1:]))

    def read(self, streams, reader, norm):
        factors = self.cast(self.w(reader + ".read_logit").sigmoid())
        mix = self.cast(factors @ streams)
        return self.norm(mix, norm + ".weight")

    def write(self, streams, update, writer):
        forget = self.cfg["residual"]["wide_residual"]["retention"]["max_forget"]
        retention = (
            1 - forget * (-self.w(writer + ".discount.retention_logit")).sigmoid()
        )
        write = 2 * self.w(writer + ".write_logit").sigmoid()
        return self.cast(
            torch.addcmul(
                streams * retention[:, None], update[:, None, :], write[:, None]
            )
        )

    def gdp(self, x, tag):
        cfg = self.cfg["gdp"]
        heads, steps = cfg["n_v_heads"], cfg["num_householder"]
        dk, dv = cfg["qk_head_dim"], cfg["v_head_dim"]

        def conv(name):
            proj = self.linear(x, "attention.w" + name)
            kernel = self.w("attention." + name + "_conv1d.weight")
            windows = F.pad(proj, (0, 0, kernel.size(1) - 1, 0)).unfold(
                0, kernel.size(1), 1
            )
            return self.cast(F.silu((windows * kernel).sum(-1)))

        q = conv("q").view(-1, heads, dk)
        k = conv("k").view(-1, heads, steps, dk)
        v = conv("v").view(-1, heads, steps, dv)
        beta = self.linear(x, "attention.w_beta").view(-1, heads, steps).sigmoid()
        dt = self.linear(x, "attention.w_decay") + self.w("attention.decay.dt_bias")
        log_decay = -self.w("attention.decay.A_log").exp() * F.softplus(dt)
        out = self.cast(delta_product(q, k, v, log_decay, beta))
        self.record(tag + ".delta", out)
        gate = self.linear(x, "attention.wo_gate").view_as(out)
        gated = self.norm(out * F.silu(gate), "attention.o_norm.weight")
        return self.linear(gated.flatten(1), "attention.wo")

    def attention(self, x, tag):
        # NoPE, single KV head. For T <= index_topk every causal key is selected.
        q = self.linear(x, "attention.wq").view(len(x), self.cfg["n_heads"], -1)
        k = self.linear(x, "attention.wk")
        v = self.linear(x, "attention.wv")
        if self.cfg["dsa"]["fp8_kv_cache"] and not self.args.no_fp8:
            k, v = fp8(k, block=128), fp8(v, block=128)
        scores = q @ k.T / q.size(-1) ** 0.5
        mask = torch.ones(len(x), len(x), dtype=torch.bool).triu(1)
        scores.masked_fill_(mask[:, None, :], -torch.inf)
        # sparse_mqa_triton.py rounds the numerator before the V dot.
        # Each 64-key tile uses the running maximum for its BF16 cast.
        maximum = scores.amax(-1, keepdim=True)
        numerator = torch.zeros_like(q)
        for start in range(0, len(x), 64):
            block = scores[..., start : start + 64]
            running = scores[..., : start + 64].amax(-1, keepdim=True)
            probs = self.cast((block - running).exp())
            numerator += (probs @ v[start : start + 64]) * (running - maximum).exp()
        denominator = (scores - maximum).exp().sum(-1, keepdim=True)
        context = self.cast(numerator / denominator).flatten(1)
        self.record(tag + ".context", context)
        return self.linear(context, "attention.wo")

    def mlp(self, x, name):
        scale = self.cfg["squared_relu_tanh_clamp_scale"]
        hidden = self.linear(x, name + ".w1")
        clamped = scale * torch.tanh(hidden / scale)
        if name.startswith("experts."):
            # moe.clamped_relu2 rounds before squaring, unlike the dense MLP.
            clamped = self.cast(clamped)
        activated = clamped.relu().square()
        return self.linear(self.cast(activated), name + ".w2")

    def moe(self, shortcut, x, tag):
        cfg = self.cfg["moe"]
        scores = project(shortcut, self.w("gate.weight")).sigmoid()
        keys = scores + self.w("router_biases")
        ids = keys.topk(cfg["num_experts_per_tok"]).indices
        weights = scores.gather(1, ids)
        weights = weights / weights.sum(-1, keepdim=True) * cfg["routed_scale"]
        self.record(tag + ".experts", ids)
        self.record(tag + ".weights", weights)
        latent = self.linear(shortcut, "routed_expert_down_proj")
        combined = torch.zeros_like(latent)
        for expert in ids.unique().tolist():
            rows, slots = torch.where(ids == expert)
            y = self.mlp(latent[rows], f"experts.{expert}")
            combined[rows] += weights[rows, slots, None] * y
        combined = self.norm(self.cast(combined), "routed_expert_norm.weight")
        routed = self.linear(combined, "routed_expert_up_proj")
        shared = self.mlp(x, "shared_experts")
        self.record(tag + ".routed", routed)
        self.record(tag + ".shared", shared)
        return routed + shared, ids

    def run(self):
        tokens = self.args.tokens
        pattern = self.cfg["hybrid_layer_pattern"]
        n_streams = self.cfg["residual"]["wide_residual"]["num_residuals"]
        if len(tokens) > self.cfg["dsa"]["topk"]:
            raise ValueError("This reference only handles prefixes within DSA top-k")
        if not all(0 <= t < self.cfg["vocab_size"] for t in tokens):
            raise ValueError("Token outside the vocabulary")
        if self.args.layers is not None and not 1 <= self.args.layers <= len(pattern):
            raise ValueError(f"--layers must be between 1 and {len(pattern)}")
        with self.mappings():
            embed = self.tensor("tok_embeddings.weight")[tokens].float()
            streams = self.record("embed", embed[:, None, :].repeat(1, n_streams, 1))

        # A replay feeds every sublayer the native inputs, including the
        # shortcut before its mixer. This isolates errors from earlier layers.
        replay = None
        if self.args.replay_trace:
            count = n_streams * self.cfg["dim"]
            stride = len(pattern) * count + self.cfg["dim"] + self.cfg["vocab_size"]
            trace = np.memmap(self.args.replay_trace, dtype="<f4", mode="c").reshape(
                len(tokens), stride
            )
            replay = torch.from_numpy(trace[:, : len(pattern) * count]).reshape(
                len(tokens), len(pattern), n_streams, -1
            )

        for i, kind in enumerate(pattern[: self.args.layers]):
            # Nano stores the MoE tensors under the preceding mixer's number.
            with self.mappings(f"layers.{i - 1 if kind == 'E' else i}."):
                tag = f"layer.{i}"
                branch = "attention" if kind in "M*" else "ffn"
                conn = branch + "_connection"
                x = self.read(streams, conn + ".reader", branch + "_norm")
                self.record(tag + ".input", x)
                info = {"layer": i, "kind": kind}
                if kind in "M*":
                    before_mixer = streams
                    update = self.gdp(x, tag) if kind == "M" else self.attention(x, tag)
                elif kind == "-":
                    update = self.mlp(x, "ffn.ffn")
                elif kind == "E":
                    shortcut = self.read(
                        before_mixer, "shortcut_moe_reader", "shortcut_moe_pre_norm"
                    )
                    self.record(tag + ".shortcut", shortcut)
                    update, ids = self.moe(shortcut, x, tag)
                    info["experts"] = ids.tolist()
                else:
                    raise ValueError(f"Unknown sublayer {kind}")
                self.record(tag + ".update", update)
                streams = self.write(streams, update, conn + ".writer")
                self.record(tag, streams)
                info["rms"] = streams.square().mean(-1).sqrt().tolist()
                info["first8"] = streams[:, :, :8].tolist()
                if replay is not None:
                    native = replay[:, i]
                    cos = F.cosine_similarity(
                        native.flatten(1).double(), streams.flatten(1).double()
                    )
                    info["min_cosine"] = cos.min().item()
                    if not torch.all(cos >= 0.999):
                        raise AssertionError(f"{tag} replay cosine {cos}")
                    streams = native
                print(json.dumps(info, allow_nan=False), flush=True)

        if self.args.layers is None or self.args.layers >= len(pattern):
            with self.mappings():
                x = self.record(
                    "norm", self.read(streams, "wide_residual_readout", "norm")
                )
                head = self.tensor("output.weight")
                logits = torch.cat(
                    [project(x, part.float()) for part in head.split(8192)], -1
                )
                self.record("logits", logits)
                values, ids = logits.topk(10)
                print(
                    json.dumps(
                        {
                            "tokens": tokens,
                            "top_ids": ids.tolist(),
                            "top_logits": values.tolist(),
                        },
                        allow_nan=False,
                    )
                )


def check_native(args, archive):
    """Compare every residual stream row and the complete distribution on each prefix."""
    result = subprocess.run(
        [args.check_native, "generate-native", args.model, "1", "2", "--trace"],
        input=" ".join(map(str, args.tokens)).encode(),
        stdout=subprocess.PIPE,
        check=True,
    )
    with np.load(archive) as expected:
        names = [f"layer.{i}" for i in range(72)] + ["norm", "logits"]
        columns = [expected[name][0].size for name in names]
        actual = np.frombuffer(result.stdout, dtype="<f4").reshape(
            len(args.tokens), sum(columns)
        )
        offset = 0
        minima = []
        for name, count in zip(names, columns):
            x = actual[:, offset : offset + count].astype(np.float64)
            y = expected[name].reshape(x.shape).astype(np.float64)
            offset += count
            cos = (x * y).sum(1) / (
                np.linalg.norm(x, axis=1) * np.linalg.norm(y, axis=1)
            )
            minima.append(float(cos.min()))
            if not np.all(cos >= (0.98 if name == "logits" else 0.95)):
                raise AssertionError(f"{name} cosine {cos}")
        report = {
            "min_layer_cosine": min(minima[:-2]),
            "min_norm_cosine": minima[-2],
            "logit_cosine": cos.tolist(),
            "top1_native": x.argmax(1).tolist(),
            "top1_reference": y.argmax(1).tolist(),
        }
        print(json.dumps(report, allow_nan=False))
        np.testing.assert_array_equal(x.argmax(1), y.argmax(1))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        type=Path,
        default=Path.home() / "Documents/Strata/Models/NemoChonk-Nano",
    )
    parser.add_argument("--tokens", nargs="+", type=int, default=[1, 1000, 1234])
    parser.add_argument(
        "--layers", type=int, help="Stop after N sublayers, skipping the head"
    )
    parser.add_argument(
        "--dump", type=Path, help="Save per-token tensors in an NPZ archive"
    )
    parser.add_argument(
        "--fp32", action="store_true", help="Disable BF16 rounding of activations"
    )
    parser.add_argument(
        "--no-fp8",
        action="store_true",
        help="Use stored BF16 trunk weights and skip FP8 rounding",
    )
    parser.add_argument(
        "--check-native", type=Path, help="Compare the dump to a Splash executable"
    )
    parser.add_argument(
        "--replay-trace",
        type=Path,
        help="Check sublayers on inputs from a generate-native --trace file",
    )
    args = parser.parse_args()
    if args.replay_trace and (args.check_native or args.no_fp8 or args.fp32):
        parser.error(
            "--replay-trace checks each layer separately in the default precision"
        )
    if args.check_native and (not args.dump or args.layers or args.fp32 or args.no_fp8):
        parser.error("--check-native needs --dump and the default full-model precision")
    with torch.inference_mode(), ExitStack() as stack:
        dump = stack.enter_context(ZipFile(args.dump, "w")) if args.dump else None
        Reference(args, dump).run()
    if args.check_native:
        check_native(args, args.dump)


if __name__ == "__main__":
    main()
