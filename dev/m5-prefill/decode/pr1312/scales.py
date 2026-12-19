"""CPU-only full check using pinned Mistral Python functions extracted from source."""

import ast
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

torch.set_num_threads(2)
torch.set_num_interop_threads(1)
root = Path(sys.argv[1]) / "vllm"
model = Path(sys.argv[2])
MXFP8_VALUE_DTYPE = torch.float8_e4m3fn
MXFP8_BLOCK_SIZE = 32
current_platform = SimpleNamespace(is_cuda=lambda: False)


def extract(path, names):
    for node in ast.parse((root / path).read_text()).body:
        if isinstance(node, ast.FunctionDef) and node.name in names:
            exec("from __future__ import annotations\n" + ast.unparse(node), globals())


extract(
    "models/mistral/mistral_large5/nvidia/model.py",
    ["mxfp8_scale_exponents", "quantize_weight_to_mxfp8"],
)
extract(
    "transformers_utils/configs/mistral.py",
    [
        "_is_ocp_mxfp8",
        "drop_trunk_quantization_without_scales",
        "_remap_mistral_quantization_args",
    ],
)
extract(
    "model_executor/layers/quantization/utils/mxfp8_utils.py",
    ["_mxfp8_e4m3_quantize_torch"],
)
params = json.loads((model / "params.json").read_text())
print(
    "drop",
    globals()["drop_trunk_quantization_without_scales"](
        params,
        json.loads((model / "consolidated.safetensors.index.json").read_text())[
            "weight_map"
        ],
    ),
)
print(
    globals()["_remap_mistral_quantization_args"](params, is_dsa=True)[
        "quantization_config"
    ]
)


def feat_w(x, s):
    a = np.minimum(abs(x) / s, 448.0)
    step = ((np.maximum(a, 2.0**-6).view(np.uint32) & 0x7F800000) - (3 << 23)).view(
        np.float32
    )
    q = np.copysign(np.rint(a / step) * step * s, x)
    bits = (q / s * 2.0**-8).astype(np.float16).view(np.uint16)
    return (((bits >> 7) & 127) | ((bits >> 8) & 128)).astype(np.uint8)


def feat_x(x, floor=0):
    m, p = np.frexp(np.maximum(np.max(abs(x), axis=-1, keepdims=True), floor))
    step = np.maximum(np.frexp(x)[1] - 4, p - 18 + (m > 0.875))
    return np.ldexp(np.rint(np.ldexp(x, -step)), step)


hashes = {
    k: v
    for v, k in (line.split() for line in Path(sys.argv[3]).read_text().splitlines())
}
n = t = diff = off = 0
emin, emax = 255, 0
for shard in sorted(model.glob("consolidated-*.safetensors")):
    with shard.open("rb") as f:
        h = json.loads(f.read(int.from_bytes(f.read(8), "little")))
        o = f.tell()
    for name in sorted(h):
        if not (name.startswith("layers.") and name.endswith(".qscale_weight")):
            continue
        ww, ss = h[name[: -len("qscale_weight")] + "weight"], h[name]

        def read(header, dtype):
            return np.memmap(
                shard,
                dtype,
                "r",
                o + header["data_offsets"][0],
                shape=tuple(header["shape"]),
            )

        scale = read(ss, "<f4")
        emin = min(emin, int(scale.min().view(np.uint32) >> 23))
        emax = max(emax, int(scale.max().view(np.uint32) >> 23))
        digest = hashlib.sha256()
        exponents = bytearray()
        for rows in np.array_split(
            np.arange(ww["shape"][0]), max(1, ww["shape"][0] // 128)
        ):
            w = torch.from_numpy(read(ww, "<u2")[rows]).view(torch.bfloat16)
            s = torch.from_numpy(scale[rows])
            q, e = globals()["quantize_weight_to_mxfp8"](w, s)
            digest.update(q.view(torch.uint8).numpy().tobytes())
            exponents.extend(e.numpy().tobytes())
            x = w.float().numpy().reshape(-1, 32)
            d = s.numpy().reshape(-1, 1)
            diff += np.count_nonzero(
                q.view(torch.uint8).numpy().reshape(x.shape) != feat_w(x, d)
            )
            off += np.count_nonzero(q.float().numpy().reshape(x.shape) * d != x)
            n += w.numel()
        digest.update(exponents)
        assert hashes.pop(name.removesuffix(".qscale_weight")) == digest.hexdigest(), (
            name
        )
        t += 1
assert not hashes and t == 104 and diff == 0
print("resident Metal SHA256 matched", t)
print(
    "all_tensors, all_weights, codes_mismatch, original_bf16_changes, all_min_max_exponent",
    t,
    n,
    diff,
    off,
    emin,
    emax,
)
rng = np.random.default_rng(42)
v = torch.from_numpy(rng.standard_normal((8192, 32)).astype(np.float32)).bfloat16()
x = v.float().numpy()
x[:5, :] = 0
x[:5, 0] = [0.0, 447.0, 448.0, 450.0, 1.0]
x[:5, 1:5] = [2.0**-10, 3 * 2.0**-10, 1.0625, 1.1875]
x = torch.from_numpy(x).bfloat16()
q, e = globals()["_mxfp8_e4m3_quantize_torch"](x)
y = q.float().numpy() * np.exp2(e.float().numpy() - 127)
print(
    "X elements, mismatch", x.numel(), np.count_nonzero(y != feat_x(x.float().numpy()))
)
for a in [0.0, 2.0**-52, 2.0**-51, 2.0**-50, 2.0**-35]:
    x = np.zeros((1, 128), np.float32)
    x[0, 0] = a
    print("peak, fused, floor1e-10", a, feat_x(x)[0, 0], feat_x(x, 1e-10)[0, 0])
extract("models/mistral/mistral_large5/nvidia/moe.py", ["clamped_relu2"])
xx = torch.zeros(1, 32, dtype=torch.bfloat16)
xx[0, 0] = 2.953125
dense = (16 * torch.tanh(xx.float() / 16)).relu().square().bfloat16()
routed = globals()["clamped_relu2"](xx, 16.0)
for name, val in [("dense", dense), ("routed", routed)]:
    q, e = globals()["_mxfp8_e4m3_quantize_torch"](val)
    print(
        name,
        "before and after mx",
        val[0, 0].item(),
        (q.float() * torch.exp2(e.float() - 127))[0, 0].item(),
    )
xx = torch.zeros(1, 128, dtype=torch.bfloat16)
xx[0, 0] = 2.0**-52
for floor in [0.0, 1e-10]:
    s = (
        (
            (xx.float().abs().amax().clamp_min(floor) / 448.0).view(torch.int32)
            + 0x007FFFFF
        )
        .bitwise_and(0x7F800000)
        .view(torch.float32)
    )
    y = (xx.float() / s).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float() * s
    print("floor,scale,decoded", floor, s.item(), y[0, 0].item())
    assert np.array_equal(feat_x(xx.float().numpy(), floor), y.numpy())
