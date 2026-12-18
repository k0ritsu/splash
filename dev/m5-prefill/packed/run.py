"""Isolated Metal prefill benchmark. Run with the repository's .venv/bin/python3."""

import argparse
import csv
import fcntl
import json
import platform
import statistics
import subprocess
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
CASES = {
    "expert_w1": ("layers.12.experts.0.w1", 4096, 768),
    "expert_w2": ("layers.12.experts.0.w2", 768, 4096),
    "wq": ("layers.5.attention.wq", 4096, 3072),
    "ffn_w1": ("layers.1.ffn.ffn.w1", 12288, 3072),
    "ffn_w2": ("layers.1.ffn.ffn.w2", 3072, 12288),
}
FORMATS = ["i4", "i8", "e4m3", "e5m2", "e2m1", "mx4", "mx8"]
FP4 = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6], np.float32)


def tensor(model, index, key, shape, dtype):
    with (model / index[key]).open("rb") as f:
        header = json.loads(f.read(int.from_bytes(f.read(8), "little")))
        entry = header[key]
        if entry["shape"] != list(shape) or entry["dtype"] != dtype:
            raise ValueError(f"{key}: {entry}")
        start, end = entry["data_offsets"]
        f.seek(start, 1)
        return np.frombuffer(
            f.read(end - start), {"U8": "u1", "F32": "<f4", "BF16": "<u2"}[dtype]
        ).reshape(shape)


def expand4(codes):
    both = np.empty((*codes.shape, 2), np.uint8)
    both[..., 0] = codes & 15
    both[..., 1] = codes >> 4
    q = both.reshape(len(codes), -1)
    return np.where(q < 8, 1.0, -1.0).astype("f4") * FP4[q & 7]


def weights(model, case):
    prefix, n, k = CASES[case]
    index = json.loads((model / "consolidated.safetensors.index.json").read_text())[
        "weight_map"
    ]
    if case.startswith("expert"):
        codes = tensor(model, index, prefix + ".weight", (n, k // 2), "U8")
        exp = tensor(model, index, prefix + ".weight_scale", (n, k // 32), "U8")
        w = (
            expand4(codes).reshape(n, -1, 32)
            * np.exp2(exp.astype("f4") - 127)[..., None]
        )
        return w.reshape(n, k), (codes, exp), None
    bits = tensor(model, index, prefix + ".weight", (n, k), "BF16")
    scales = tensor(model, index, prefix + ".qscale_weight", (n, k // 32), "F32")
    return (bits.astype("u4") << 16).view("f4"), None, scales


def fp8(values, e5=False):
    """Saturate finite magnitudes, round ties to even, then decode via exponent and fraction."""
    bits, bias, limit = (2, 15, 57344) if e5 else (3, 7, 448)
    mag = np.minimum(np.abs(values), np.float32(limit))
    exponent = np.frexp(np.maximum(mag, np.float32(2.0 ** (1 - bias))))[1] - 1
    q = np.rint(np.ldexp(mag, bits - exponent)).astype("u1")
    code = q + ((exponent + bias - 1) << bits).astype("u1")
    e = (code >> bits).astype("i4")
    mant = (code & ((1 << bits) - 1)).astype("f4") / (1 << bits)
    decoded = np.ldexp(mant + (e > 0), np.maximum(e, 1) - bias)
    neg = values < 0
    return code | (neg.astype("u1") << 7), np.where(neg, -decoded, decoded)


def mx(values, four=False, scale=None):
    rows = values.reshape(-1, 32)
    if scale is None:
        peak = np.max(np.abs(rows), axis=1)
        scale = np.exp2(
            np.ceil(np.log2(np.where(peak == 0, 1, peak / (6 if four else 448))))
        )
    scale = scale.reshape(-1, 1)
    exp = np.log2(scale) + 127
    if not ((exp >= 1) & (exp < 255) & (exp == np.floor(exp))).all():
        raise ValueError("Invalid UE8M0 scale")
    norm = rows / scale
    codes, decoded = fp4(norm) if four else fp8(norm)
    return codes, exp.astype("u1"), (decoded * scale).astype("f2")


def fp4(values):
    # At midpoint ties select the adjacent even code.
    mag = np.abs(values)
    q = np.zeros(mag.shape, "u1")
    for j, mid in enumerate((FP4[1:] + FP4[:-1]) * 0.5):
        q += (mag >= mid) if j % 2 else (mag > mid)
    q |= (values < 0).astype("u1") << 3
    packed = q[:, ::2] | (q[:, 1::2] << 4)
    return packed, expand4(packed)


def check_formats():
    # Exhaust finite positive codes, zero, and rounding at all FP8 midpoints.
    for e5, bias, bits, limit in [(False, 7, 3, 126), (True, 15, 2, 123)]:
        codes = np.arange(limit + 1)
        frac = (codes % (1 << bits)) / (1 << bits)
        e = codes >> bits
        v = np.ldexp((e != 0) + frac, np.maximum(1, e) - bias).astype("f4")
        out, q = fp8(v, e5)
        np.testing.assert_array_equal(out, codes)
        np.testing.assert_array_equal(q, v)
        mid = (v[:-1] + v[1:]) * 0.5
        np.testing.assert_array_equal(fp8(mid, e5)[0], codes[:-1] + codes[:-1] % 2)
    np.testing.assert_array_equal(
        fp4(FP4.reshape(1, -1))[0], [[0x10, 0x32, 0x54, 0x76]]
    )
    np.testing.assert_array_equal(mx(np.zeros((1, 32), "f4"))[1], [[127]])


def prepare(w, fmt, native4, native8):
    if fmt == "mx4" and native4 is not None:
        return *native4, w.astype("f2")
    n, k = w.shape
    nibble = fmt in ("i4", "e2m1", "mx4")
    data = np.empty((n, k // (2 if nibble else 1)), "u1")
    is_mx = fmt.startswith("mx")
    scales = np.empty((n, k // 32), "u1") if is_mx else np.empty((n, 1), "f4")
    ref = np.empty(w.shape, "f2")
    for start in range(0, n, 256):
        sl = slice(start, start + 256)
        v = w[sl]
        if is_mx:
            src = native8[sl] if fmt == "mx8" and native8 is not None else None
            codes, exp, decoded = mx(v, fmt == "mx4", src)
            data[sl] = codes.reshape(data[sl].shape)
            scales[sl] = exp.reshape(scales[sl].shape)
            ref[sl] = decoded.reshape(v.shape)
            continue
        limit = {"i4": 7, "i8": 127, "e4m3": 448, "e5m2": 57344, "e2m1": 6}[fmt]
        peak = np.max(np.abs(v), axis=1, keepdims=True)
        scale = np.where(peak == 0, 1, peak / limit)
        scaled = v / scale
        if fmt in ("i4", "i8"):
            decoded = np.rint(scaled)
            codes = decoded.astype("i1").view("u1")
            if nibble:
                codes = (codes[:, ::2] & 15) | (codes[:, 1::2] << 4)
        elif fmt == "e2m1":
            codes, decoded = fp4(scaled)
        else:
            codes, decoded = fp8(scaled, fmt == "e5m2")
        data[sl], scales[sl], ref[sl] = codes, scale, decoded * scale
    return data, scales, ref


def compile_bench(build):
    def run(*cmd):
        subprocess.run(["xcrun", *cmd], check=True, cwd=build)

    run(
        "metal",
        "-std=metal4.0",
        "-fno-fast-math",
        "-I",
        ROOT / "runtime",
        "-c",
        HERE / "packed.metal",
        "-o",
        "packed.air",
    )
    run("metallib", "packed.air", "-o", "packed.metallib")
    run(
        "clang++",
        "-std=c++20",
        "-fobjc-arc",
        "-O3",
        "-Wall",
        "-Wextra",
        HERE / "bench.mm",
        "-framework",
        "Foundation",
        "-framework",
        "Metal",
        "-o",
        "bench",
    )


def run_case(build, case, m, fmt, inputs, samples):
    _, n, k = CASES[case]
    cmd = [
        build / "bench",
        build / "packed.metallib",
        fmt,
        str(m),
        str(n),
        str(k),
        str(samples),
    ]
    with tempfile.TemporaryFile() as f:
        for array in inputs:
            array.tofile(f)
        f.seek(0)
        with open("/tmp/splash-m5-gpu.lock", "w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            result = subprocess.run(cmd, stdin=f, stdout=subprocess.PIPE, check=True)
    return {"case": case, **json.loads(result.stdout)}


def summarize(row):
    medians = {k: statistics.median(v) for k, v in row["gpu_us"].items()}
    baseline = medians["pre16"]
    return {
        **{k: row[k] for k in ("case", "m", "n", "k", "format", "w_bytes")},
        **{
            k + "_us": round(medians[k], 3) if k in medians else ""
            for k in (
                "pre16",
                "unpack_w",
                "pack_x",
                "unpack_x",
                "staged",
                "fused",
                "pack_fused",
            )
        },
        "staged_over_pre16": round(medians["staged"] / baseline, 4),
        "fused_over_pre16": round(medians["fused"] / baseline, 4),
        "from_half_over_pre16": round(
            medians.get("pack_fused", medians["fused"]) / baseline, 4
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        type=Path,
        default=Path.home() / "Documents/Strata/Models/NemoChonk-Nano",
    )
    parser.add_argument("--cases", nargs="+", choices=CASES, default=list(CASES))
    parser.add_argument("--formats", nargs="+", choices=FORMATS, default=FORMATS)
    parser.add_argument(
        "--rows",
        nargs="+",
        type=int,
        choices=[8, 16, 32, 64, 128, 256],
        default=[8, 64, 128],
    )
    parser.add_argument("--samples", type=int, default=11)
    parser.add_argument("--out", type=Path, default=HERE / "results")
    args = parser.parse_args()
    if args.samples < 1:
        parser.error("--samples must be positive")
    check_formats()
    args.out.mkdir(exist_ok=True, parents=True)
    meta = {
        "macOS": platform.mac_ver()[0],
        "numpy": np.__version__,
        "seed": 42,
        "shapes": CASES,
        "samples": args.samples,
        "metal": subprocess.check_output(
            ["xcrun", "metal", "-v"], stderr=subprocess.STDOUT, text=True
        ).splitlines()[0],
    }
    with tempfile.TemporaryDirectory() as d:
        build = Path(d)
        compile_bench(build)
        (args.out / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
        with (
            (args.out / "raw.jsonl").open("w") as raw,
            (args.out / "median.csv").open("w") as csvfile,
        ):
            writer = None
            for case in args.cases:
                w, native4, native8 = weights(args.model, case)
                for fmt in args.formats:
                    packed = prepare(w, fmt, native4, native8)
                    for m in args.rows:
                        x = (
                            np.random.default_rng(42)
                            .standard_normal((m, w.shape[1]), dtype="f4")
                            .astype("f2")
                        )
                        activation = mx(x.astype("f4")) if fmt.startswith("mx") else ()
                        row = run_case(
                            build, case, m, fmt, (x, *activation, *packed), args.samples
                        )
                        print(json.dumps(row, sort_keys=True), file=raw, flush=True)
                        summary = summarize(row)
                        if writer is None:
                            writer = csv.DictWriter(
                                csvfile, fieldnames=summary, lineterminator="\n"
                            )
                            writer.writeheader()
                        writer.writerow(summary)
                        csvfile.flush()
                        print(
                            case,
                            fmt,
                            m,
                            summary["pre16_us"],
                            summary["fused_us"],
                            flush=True,
                        )


if __name__ == "__main__":
    main()
