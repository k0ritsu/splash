"""Check the production Metal kernels on adversarial and frozen Nano inputs."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "integer"))
from study import E2M1, MODEL, Bank, bf16

work = Path(sys.argv[1]).resolve()
lib = Path(sys.argv[2]).resolve()


def run(rows, n, k, mode):
    subprocess.run(
        [work / "test", lib, str(rows), str(n), str(k), mode], cwd=work, check=True
    )
    y = np.fromfile(work / "result.bin", "<u4")
    assert not (y & 65535).any()
    return (y >> 16).reshape(-1, n)


def units(bits):
    b = int(bits)
    e = (b >> 7) & 255
    return (-1 if b & 32768 else 1) * ((b & 127) + (128 if e else 0)) << max(e - 1, 0)


def exact(x, w):
    # Arbitrary-precision integers in units of 2^-266. Compare the
    # remainder directly with one half, without an FP32/64 conversion.
    s = sum(units(a) * units(b) for a, b in zip(x, w, strict=True))
    return rounded_integer(s, 133)


def rounded_integer(s, minimum):
    shift = max(minimum, abs(s).bit_length() - 8)
    q, rem = divmod(abs(s), 1 << shift)
    q += rem > 1 << (shift - 1) or (rem == 1 << (shift - 1) and q % 2)
    return (32768 if s < 0 else 0) | min(0x7F80, (shift - minimum) * 128 + q)


def adversarial():
    # FP64 can lose the final unit just below the overflow midpoint.
    limit = np.array([255 * 2.0**120, 2.0**119, -1.0])
    counts = [0, 0]
    direct, _ = fp64(np.ones((1, 3)), np.stack([limit, -limit]), counts)
    np.testing.assert_array_equal(direct, [[0x7F7F, 0xFF7F]])
    assert counts == [2, 2]
    rng = np.random.default_rng(20261218)
    k, n = 12288, 64
    x = np.zeros((4, 40960), dtype="u2")
    x[0, :k] = 0x3F80
    x[1, :k] = rng.integers(1, 0x7F80, k)
    x[2, :k] = 0x3F00
    x[3, :k] = 0x7F7F
    w = np.zeros((n, k), dtype="u2")
    w[0, ::32][:4] = [0x3F80, 0x3B80, 0x3380, 0x2780]
    for i, t in enumerate([0, 1, 0x8001, 0x2780, 0xA780]):
        w[i + 1, :5] = [0x7F7F, 0x3F80, 0x3B80, t, 0xFF7F]
        w[i + 6, :3] = [0x3F81, 0x3B80, t]
    w[11, 0] = 1
    w[12, 0] = 0x8001
    w[13] = 0x7F7F
    w[14, 0::2], w[14, 1::2] = 0x7F7F, 0xFF7F
    w[16:] = rng.integers(0, 0x7F80, w[16:].shape) | (
        rng.integers(2, size=w[16:].shape) << 15
    )
    x.tofile(work / "x.bin")
    w.tofile(work / "w.bin")
    got = run(len(x), n, k, "dense")
    gold = np.array([[exact(a[:k], b) for b in w] for a in x])
    np.testing.assert_array_equal(got, gold)
    print(json.dumps(dict(test="integer", count=got.size, errors=0)))


def fp64(x, w, counts):
    # Round directly to nearest even on the BF16 grid.
    ref = x.astype(float) @ w.astype(float).T
    exp = np.maximum(np.frexp(ref)[1] - 8, -133)
    rounded = np.ldexp(np.rint(np.ldexp(ref, -exp)), exp)
    with np.errstate(over="ignore"):
        direct, legacy = bf16(rounded), bf16(ref)
    # Any binary64 addition tree of depth <= K has error <= gamma_K
    # times the absolute sum. Include double-rounding differences as well.
    k = x.shape[1]
    radius = (
        (k * k * 2.0**-52) * np.max(abs(x), axis=1)[:, None] * np.max(abs(w), axis=1)
    )
    bits = np.clip(direct & 0x7FFF, 1, 0x7F7F) << 16
    left = ((bits - 32768).view("f4")).astype(float)
    right = ((bits + 32768).view("f4")).astype(float)
    near = (np.minimum(abs(abs(ref) - left), abs(abs(ref) - right)) <= radius) | (
        (direct & 0x7FFF) >= 0x7F80
    )
    for i, j in np.argwhere(near | (direct != legacy) | (rounded == 0)):
        result = exact(bf16(x[i]), bf16(w[j]))
        counts[0] += 1
        counts[1] += int(result != direct[i, j])
        direct[i, j] = result
    return direct, legacy


def expert(first):
    k, n, rows = (768, 4096, 32) if first else (4096, 768, 1024)
    x = np.memmap(work / ("x1.bin" if first else "x2.bin"), "u2", "r").reshape(
        -1, 40960
    )[:rows]
    ids = np.fromfile(work / "ids.bin", "u4")[: rows * 10]
    x.tofile(work / "x.bin")
    if first:
        bank = Bank(MODEL)
        with (work / "w.bin").open("wb") as stream:
            for i in range(512):
                key = f"layers.5.experts.{i}.w1"
                bank.read(key + ".weight", (n, k // 2)).tofile(stream)
                bank.read(key + ".weight_scale", (n, k // 32)).tofile(stream)
    else:
        import shutil

        shutil.copyfile(work / "bank.bin", work / "w.bin")
    bank = np.memmap(work / "w.bin", "u1", "r").reshape(512, -1)
    got = run(rows, n, k, "bank")
    gold = np.empty_like(got)
    legacy = np.empty_like(got)
    x = x[:, :768] if first else x.reshape(-1, k)
    counts = [0, 0]
    for i in np.unique(ids):
        r = np.flatnonzero(ids == i)
        q = bank[i, : n * k // 2]
        e = bank[i, n * k // 2 :].astype(int)
        assert e.min() >= 2 and e.max() <= 252
        v = E2M1[np.stack((q & 15, q >> 4), axis=1)].reshape(-1, 32)
        w = np.ldexp(v.astype(float), e[:, None] - 128).reshape(n, k)
        a = (x[r // 10 if first else r].astype("u4") << 16).view("f4")
        gold[r], legacy[r] = fp64(a, w, counts)
    print(
        json.dumps(
            dict(
                projection="w1" if first else "w2",
                integer_rechecks=counts[0],
                fp64_changes=counts[1],
            )
        )
    )
    variants = {"adaptive": got}
    if not first:
        for name in ("ordered", "fast", "mlx", "adaptive"):
            y = np.fromfile(work / f"{name}.bin", "f4").reshape(got.shape)
            variants["band126" if name == "adaptive" else name] = bf16(y)
    for name, y in variants.items():
        print(
            json.dumps(
                dict(
                    test="w1" if first else "w2",
                    mode=name,
                    count=y.size,
                    direct=int((gold != y).sum()),
                    via_fp32=int((legacy != y).sum()),
                )
            )
        )
    np.testing.assert_array_equal(gold, got)


def dense():
    bank = Bank(MODEL)
    key = "layers.0.attention.wq.weight"
    path = MODEL / bank.map[key]
    with path.open("rb") as f:
        size = int.from_bytes(f.read(8), "little")
        item = json.loads(f.read(size))[key]
    n, k = item["shape"]
    assert item["dtype"] == "BF16"
    w = np.memmap(
        path, "<u2", "r", offset=8 + size + item["data_offsets"][0], shape=(n, k)
    )
    with np.load(work / "dots.npz") as oracle:
        a = oracle["layer.0.input"]
    x = np.zeros((len(a), 40960), dtype="u2")
    x[:, :k] = bf16(a)
    x.tofile(work / "x.bin")
    w.tofile(work / "w.bin")
    got = run(len(a), n, k, "dense")
    counts = [0, 0]
    gold, legacy = fp64(a, (w.astype("u4") << 16).view("f4"), counts)
    print(
        json.dumps(
            dict(projection="wq", integer_rechecks=counts[0], fp64_changes=counts[1])
        )
    )
    np.testing.assert_array_equal(got, gold)
    print(
        json.dumps(
            dict(
                test="wq", count=got.size, direct=0, via_fp32=int((got != legacy).sum())
            )
        )
    )


def weighted():
    rng = np.random.default_rng(42)
    rows = 32
    x = np.zeros((rows, 40960), dtype="u4")
    v = x[:, :7680].reshape(rows, 10, 768)
    v[:] = bf16(rng.standard_normal(v.shape)) << 16
    f = rng.random((rows, 10), dtype="f4")
    # Exercise multiple simultaneous ambiguities per SIMD group, including
    # subnormal factors, negative ties, exact zero and maximal cancellation.
    f[0] = 1
    f[1] = 0.5
    f[2] = np.arange(10, dtype="u4").view("f4")
    f[3:7] = rng.integers(0, 0x7F800000, (4, 10), dtype="u4").view("f4")
    v[0:2] = 0
    v[0, 0::2] = 0x7F7F0000
    v[0, 1::2] = 0xFF7F0000
    v[0, 0] = 0x3F800000
    v[0, 1] = 0x3B800000
    v[0, 2, ::2] = 1 << 16
    v[0, 3, ::2] = 0
    v[1, 0] = np.arange(768, dtype="u4") << 16
    x.tofile(work / "x.bin")
    f.tofile(work / "w.bin")
    got = run(rows, 768, 10, "sum")

    def factor(b):
        e = (b >> 23) & 255
        return ((b & 0x7FFFFF) + (0x800000 if e else 0)) << max(e - 1, 0)

    gold = np.empty_like(got)
    for i in range(rows):
        weights = [factor(int(b)) for b in f[i].view("u4")]
        for j, values in enumerate((v[i] >> 16).T):
            s = sum(units(b) * w for b, w in zip(values, weights, strict=True))
            gold[i, j] = rounded_integer(s, 149)
    np.testing.assert_array_equal(got, gold)
    print(json.dumps(dict(test="weighted", count=got.size, errors=0)))


if __name__ == "__main__":
    for name in sys.argv[3:]:
        {
            "sum": weighted,
            "dense": dense,
            "edge": adversarial,
            "w1": lambda: expert(True),
            "w2": lambda: expert(False),
        }[name]()
