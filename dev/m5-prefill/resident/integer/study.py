"""CPU-only integer dot products on captured NemoChonk Nano prefill inputs."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

MODEL = Path.home() / "Documents/Strata/Models/NemoChonk-Nano"
ROWS, ROUTES, STRIDE = 1024, 10, 40960
SAMPLES, SEED = 4, 20261218
E2M1 = np.array([0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12], "i4")


def report(**fields):
    print(json.dumps(fields, allow_nan=False), flush=True)


def digest(a):
    return hashlib.sha256(a.tobytes()).hexdigest()


class Bank:
    def __init__(self, path):
        self.map = json.loads(
            (path / "consolidated.safetensors.index.json").read_text()
        )["weight_map"]
        self.shards = {}
        self.path = path

    def read(self, name, shape):
        file = self.path / self.map[name]
        if file not in self.shards:
            with file.open("rb") as f:
                size = int.from_bytes(f.read(8), "little")
                header = json.loads(f.read(size))
            self.shards[file] = header, np.memmap(file, "u1", "r", offset=8 + size)
        header, data = self.shards[file]
        spec = header[name]
        if spec["dtype"] != "U8" or spec["shape"] != list(shape):
            raise ValueError(name)
        start, end = spec["data_offsets"]
        return data[start:end].reshape(shape)


def weight_masks():
    # A set of nibbles uniquely determines the block's extrema and GCD.
    byte = np.arange(256)
    mask = ((1 << (byte & 15)) | (1 << (byte >> 4))).astype("u2")
    flags = np.arange(65536)[:, None] & (1 << np.arange(16))
    levels = np.where(flags, E2M1, 0)
    levels //= np.maximum(np.gcd.reduce(levels, axis=1, keepdims=True), 1)
    lo, hi = levels.min(axis=1), levels.max(axis=1)
    return mask, (lo >= -8) & (hi <= 7), (hi - lo <= 15)


def scaled_inputs(x):
    # The low E4M3 bits are multiples of at least 2**(peak_exponent-18).
    exp = np.frexp(abs(x).max(axis=-1, keepdims=True))[1] - 18
    scaled = np.ldexp(x, -exp)
    q = scaled.astype("i4")
    if not np.array_equal(q, scaled):
        raise ValueError("Unexpected activation grid")
    gcd = np.maximum(1, np.gcd.reduce(q, axis=-1, keepdims=True))
    return q // gcd, np.ldexp(gcd.astype("f8"), exp)


def activation_stats(name, raw):
    x = (raw.astype("u4") << 16).view("f4").reshape(-1, 32)
    if not np.isfinite(x).all():
        raise ValueError("Non-finite activation")
    q, step = scaled_inputs(x)
    lo, hi = q.min(axis=1), q.max(axis=1)
    planes = 1 + ((lo < -128) | (hi > 127)).astype(int) + ((lo < -32896) | (hi > 32639))
    report(
        projection=name,
        x_sha256=digest(raw),
        blocks=len(q),
        zero_blocks=int((abs(q).max(axis=1) == 0).sum()),
        exact_int8_planes=np.bincount(planes, minlength=4)[1:].tolist(),
        exact_affine_int8=int(((np.maximum(hi, 0) - np.minimum(lo, 0)) <= 255).sum()),
        peak_code=int(abs(q).max()),
        uniform_scale_vectors=int(
            (np.ptp(step.reshape(len(raw), -1), axis=1) == 0).sum()
        ),
    )
    return x.reshape(len(raw), 1, -1, 32)


def quantize(q, limit):
    peak = np.maximum(1, abs(q).max(axis=-1))
    step = peak / limit
    codes = np.rint(q / step[..., None]).astype("i4")
    return codes, step


def planes(q, bits, count):
    bias = 1 << (bits - 1)
    for _ in range(count):
        high = (q + bias) >> bits
        yield q - (high << bits)
        q = high
    if q.any():
        raise ValueError("Plane overflow")


def dot(x, w):
    # Products and 32-term sums fit in INT32 for signed 8-bit operands.
    return np.einsum("...k,...k->...", x, w, dtype="i4")


def compare(x, w, e):
    """x [route,1,block,32], w [1,column,block,32]."""
    sx, dx = scaled_inputs(x)
    ew = np.exp2(e.astype("f8") - 128)
    ref = np.einsum("...k,...k->...", x.astype("f8"), w * ew[..., None]).sum(axis=-1)
    dw = np.maximum(1, np.gcd.reduce(w, axis=-1))
    sw = w // dw[..., None]
    scale = dx[..., 0] * (ew * dw)

    def combine(acc):
        return (acc * scale).sum(axis=-1)

    # Signed base 256 and 16 digits. Assemble partial products in INT64.
    xdigits = list(planes(sx, 8, 3))
    wdigits = list(planes(sw, 4, 2))
    exact8 = np.zeros_like(scale, dtype="i8")
    exact4 = np.zeros_like(exact8)
    for i, a in enumerate(xdigits):
        exact8 += dot(a, sw).astype("i8") << (8 * i)
        for j, b in enumerate(wdigits):
            exact4 += dot(a, b).astype("i8") << (8 * i + 4 * j)
    if not np.array_equal(exact8, exact4):
        raise ValueError("Integer decompositions disagree")

    qx, ax = quantize(sx, 127)
    qw, aw = quantize(sw, 7)
    one = dot(qx, sw) * ax
    # The largest sum of two signed digits is 127 * (256 + 1).
    # Larger peaks use a coarser scale, rounded once before splitting.
    peak = abs(sx).max(axis=-1)
    shift = np.maximum(
        0, np.ceil(np.log2(np.maximum(peak, 32639) / 32639)).astype("i4")
    )
    approx = np.rint(np.ldexp(sx.astype("f8"), -shift[..., None])).astype("i4")
    lo, hi = planes(approx, 8, 2)
    two = np.ldexp((dot(lo, sw) + 256 * dot(hi, sw)).astype("f8"), shift)
    results = {
        "ref": ref,
        "int8_int8_exact": combine(exact8),
        "int8_int4_exact": combine(exact4),
        "int8_int8_peak": combine(one),
        "int8_int4_peak": combine(dot(qx, qw) * ax * aw),
        "exact_x_int4_peak": combine(
            sum(dot(a, qw).astype("i8") << (8 * i) for i, a in enumerate(xdigits)) * aw
        ),
        "int8_int8_adaptive": combine(two),
    }
    if x.shape[-2] == 128:
        # Simulate one rounded FP32 block sum followed by sequential FP32 addition.
        # gamma covers conversion and the left-to-right sum of the 128 blocks.
        eps = 2.0**-24
        gamma = 128 * eps / (1 - 128 * eps)
        residual = abs(sx - (approx << shift[..., None]))
        tail = combine(dot(residual, abs(sw)))
        # A looser bound needs only one precomputed scalar per operand per block.
        coarse = combine(residual.sum(axis=-1) * abs(sw).max(axis=-1))
        for kind, acc, error in (("exact", exact8, 0), ("adaptive", two, tail)):
            blocks = acc * scale
            results[kind + "_fp32"] = blocks.astype("f4").cumsum(axis=-1)[..., -1]
            rounding = gamma * abs(blocks).sum(axis=-1)
            results[kind + "_bound"] = error + rounding
            if kind == "adaptive":
                results["coarse_bound"] = coarse + rounding
    return results


def bf16(a):
    bits = a.astype("f4").view("u4")
    return (bits + 0x7FFF + ((bits >> 16) & 1)) >> 16


def midpoint(ref, mode, fp32, bound, coarse=None):
    delta = abs(fp32.astype("f8") - ref)
    if np.any(delta > bound):
        raise ValueError("Bound missed FP64 result")
    mismatch = bf16(fp32) != bf16(ref)
    # The midpoint in each BF16 interval has low halfword 0x8000.
    distance = abs((fp32.view("u4") & 0xFFFF).astype("i4") - 0x8000)
    candidates = {str(width): distance <= width for width in (0, 16, 128, 1024)}
    center = fp32.astype("f8")
    candidates["interval"] = bf16(center - bound) != bf16(center + bound)
    if coarse is not None:
        if np.any(coarse < bound):
            raise ValueError("Invalid norm bound")
        candidates["norm"] = bf16(center - coarse) != bf16(center + coarse)
    for rule, mask in candidates.items():
        report(
            projection="w2",
            mode=mode + "_fp32",
            midpoint=rule,
            dots=len(ref),
            different_bf16=int(mismatch.sum()),
            recalc=int(mask.sum()),
            missed=int((mismatch & ~mask).sum()),
        )


def evaluate(bank, path, ids, name, n, k):
    raw = np.fromfile(path, "<u2").reshape(ROWS, STRIDE)
    raw = raw[:, :k] if name == "w1" else raw.reshape(-1, k)
    x = activation_stats(name, raw)
    mask, signed, affine = weight_masks()
    rng = np.random.default_rng(SEED)
    collected = []
    fit, shifted, uniform = 0, 0, 0
    emin, emax = 255, 0
    for expert in range(512):
        key = f"layers.5.experts.{expert}.{name}"
        codes = bank.read(key + ".weight", (n, k // 2))
        e = bank.read(key + ".weight_scale", (n, k // 32))
        emin, emax = min(emin, int(e.min())), max(emax, int(e.max()))
        uniform += int((np.ptp(e, axis=1) == 0).sum())
        sets = np.bitwise_or.reduce(mask[codes.reshape(-1, 16)], axis=1)
        fit += int(signed[sets].sum())
        shifted += int(affine[sets].sum())
        cols = rng.choice(n, SAMPLES, replace=False)
        routes = np.flatnonzero(ids == expert)
        if not len(routes):
            continue
        p = codes[cols]
        q = np.stack((p & 15, p >> 4), axis=-1)
        w = E2M1[q].reshape(1, SAMPLES, -1, 32)
        indices = routes // ROUTES if name == "w1" else routes
        collected.append(compare(x[indices], w, e[None, cols]))
    report(
        projection=name,
        weight_blocks=512 * n * k // 32,
        exact_int4=fit,
        exact_affine_int4=shifted,
        exponent_range=[emin, emax],
        uniform_exponent_rows=uniform,
        weight_rows=512 * n,
    )
    values = {
        key: np.concatenate([r[key] for r in collected]).ravel() for key in collected[0]
    }
    ref = values.pop("ref")
    if len(ref) != ROWS * ROUTES * SAMPLES:
        raise ValueError("Incomplete coverage")
    if name == "w2":
        for kind in ("exact", "adaptive"):
            midpoint(
                ref,
                kind,
                values.pop(kind + "_fp32"),
                values.pop(kind + "_bound"),
                values.pop("coarse_bound") if kind == "adaptive" else None,
            )
    for key, y in values.items():
        err = y - ref
        report(
            projection=name,
            mode=key,
            dots=len(y),
            relative_l2=float(np.sqrt((err**2).sum() / (ref**2).sum())),
            rmse=float(np.sqrt(np.mean(err**2))),
            max_abs=float(abs(err).max()),
            different=int(np.count_nonzero(err)),
            different_bf16=int(np.count_nonzero(bf16(ref) != bf16(y))),
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("--model", default=MODEL, type=Path)
    args = parser.parse_args()
    ids = np.fromfile(args.capture / "ids.bin", "<u4").reshape(ROWS, ROUTES)
    if ids.max() >= 512 or (np.diff(np.sort(ids, axis=1), axis=1) == 0).any():
        raise ValueError("Invalid routing")
    report(
        layer=5,
        ids_sha256=digest(ids),
        assignments=ids.size,
        active_experts=len(np.unique(ids)),
        seed=SEED,
        columns_per_expert=SAMPLES,
        numpy=np.__version__,
    )
    bank = Bank(args.model)
    evaluate(bank, args.capture / "x1.bin", ids, "w1", 4096, 768)
    evaluate(bank, args.capture / "x2.bin", ids, "w2", 768, 4096)


if __name__ == "__main__":
    main()
