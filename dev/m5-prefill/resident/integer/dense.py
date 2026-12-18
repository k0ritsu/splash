"""Measure exact signed integer coverage of dense checkpoint blocks on CPU."""

import json

import numpy as np
from study import MODEL, Bank


def load(bank, name, dtype):
    path = bank.path / bank.map[name]
    with path.open("rb") as f:
        n = int.from_bytes(f.read(8), "little")
        item = json.loads(f.read(n))[name]
    assert item["dtype"] == dtype
    return np.memmap(
        path,
        "<u2" if dtype == "BF16" else "<f4",
        mode="r",
        offset=8 + n + item["data_offsets"][0],
        shape=tuple(item["shape"]),
    )


def measure(name, kind, x):
    # Every BF16 value is a signed integer times 2^(frexp exponent - 8).
    # If nonzero magnitudes span more than 128x, no signed INT8 can fit.
    peak = abs(x).max(1)
    low = np.where(x == 0, np.inf, abs(x)).min(1)
    possible = x[peak <= low * 128]
    exp = np.frexp(abs(possible))[1]
    units = np.where(
        (possible == 0).all(1), 0, np.where(possible == 0, 999, exp).min(1)
    )
    v = np.ldexp(possible, 8 - units[:, None]).astype("i4")
    v //= np.maximum(1, np.gcd.reduce(v, axis=1, keepdims=True))
    lo, hi = v.min(1), v.max(1)
    for bits in (8, 4):
        bound = 1 << (bits - 1)
        scale = np.where(peak == 0, 1, peak / (bound - 1))[:, None]
        err = np.rint(x / scale) * scale - x
        print(
            json.dumps(
                dict(
                    name=name,
                    kind=kind,
                    bits=bits,
                    blocks=len(x),
                    exact=int(((lo >= -bound) & (hi < bound)).sum()),
                    peak_relative_l2=float(
                        np.sqrt((err**2).sum(dtype=float) / (x**2).sum(dtype=float))
                    ),
                )
            )
        )


bank = Bank(MODEL)
for name in (
    "layers.0.attention.wq",
    "layers.5.attention.wq",
    "layers.5.shared_experts.w1",
    "layers.5.shared_experts.w2",
):
    x = (
        (load(bank, name + ".weight", "BF16").astype("u4") << 16)
        .view("f4")
        .reshape(-1, 32)
    )
    assert np.isfinite(x).all()
    measure(name, "bf16", x)
    if name + ".qscale_weight" in bank.map:
        s = load(bank, name + ".qscale_weight", "F32").reshape(-1, 1)
        a = np.minimum(abs(x) / s, 448)
        step = np.exp2(np.frexp(np.maximum(a, 2.0**-6))[1].astype("f4") - 4)
        measure(name, "mxfp8", np.copysign(np.rint(a / step) * step * s, x))
