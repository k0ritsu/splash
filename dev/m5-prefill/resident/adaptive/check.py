"""Check the production Metal kernels on adversarial and frozen Nano inputs."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "integer"))
from study import Bank, E2M1, MODEL, bf16

work = Path(sys.argv[1]).resolve()
lib = Path(sys.argv[2]).resolve()


def run(rows, n, k, mode):
    subprocess.run([work / "test", lib, str(rows), str(n), str(k), mode], cwd=work, check=True)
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
    shift = max(133, abs(s).bit_length() - 8)
    q, rem = divmod(abs(s), 1 << shift)
    q += rem > 1 << (shift - 1) or (rem == 1 << (shift - 1) and q % 2)
    return (32768 if s < 0 else 0) | min(0x7f80, (shift - 133) * 128 + q)


def adversarial():
    rng = np.random.default_rng(20261218)
    k, n = 12288, 64
    x = np.zeros((4, 40960), dtype="u2")
    x[0, :k] = 0x3f80
    x[1, :k] = rng.integers(1, 0x7f80, k)
    x[2, :k] = 0x3f00
    x[3, :k] = 0x7f7f
    w = np.zeros((n, k), dtype="u2")
    w[0, ::32][:4] = [0x3f80, 0x3b80, 0x3380, 0x2780]
    for i, t in enumerate([0, 1, 0x8001, 0x2780, 0xa780]):
        w[i + 1, :5] = [0x7f7f, 0x3f80, 0x3b80, t, 0xff7f]
        w[i + 6, :3] = [0x3f81, 0x3b80, t]
    w[11, 0] = 1
    w[12, 0] = 0x8001
    w[13] = 0x7f7f
    w[14, 0::2], w[14, 1::2] = 0x7f7f, 0xff7f
    w[16:] = rng.integers(0, 0x7f80, w[16:].shape) | (rng.integers(2, size=w[16:].shape) << 15)
    x.tofile(work / "x.bin")
    w.tofile(work / "w.bin")
    got = run(len(x), n, k, "dense")
    gold = np.array([[exact(a[:k], b) for b in w] for a in x])
    np.testing.assert_array_equal(got, gold)
    print(json.dumps(dict(test="integer", count=got.size, errors=0)))


def fp64(x, w):
    # Round directly to nearest even on the BF16 grid.
    ref = x.astype(float) @ w.astype(float).T
    exp = np.maximum(np.frexp(ref)[1] - 8, -133)
    rounded = np.ldexp(np.rint(np.ldexp(ref, -exp)), exp)
    return bf16(rounded), bf16(ref)


def expert(first):
    k, n, rows = (768, 4096, 32) if first else (4096, 768, 1024)
    x = np.memmap(work / ("x1.bin" if first else "x2.bin"), "u2", "r").reshape(-1, 40960)[:rows]
    ids = np.fromfile(work / "ids.bin", "u4")[:rows * 10]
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
    for i in np.unique(ids):
        r = np.flatnonzero(ids == i)
        q = bank[i, :n * k // 2]
        e = bank[i, n * k // 2:].astype(int)
        assert e.min() >= 2 and e.max() <= 252
        v = E2M1[np.stack((q & 15, q >> 4), axis=1)].reshape(-1, 32)
        w = np.ldexp(v.astype(float), e[:, None] - 128).reshape(n, k)
        a = (x[r // 10 if first else r].astype("u4") << 16).view("f4")
        gold[r], legacy[r] = fp64(a, w)
    variants = {"adaptive": got}
    if not first:
        for name in ("ordered", "fast", "mlx", "adaptive"):
            y = np.fromfile(work / f"{name}.bin", "f4").reshape(got.shape)
            variants["band126" if name == "adaptive" else name] = bf16(y)
    for name, y in variants.items():
        print(json.dumps(dict(test="w1" if first else "w2", mode=name, count=y.size,
                              direct=int((gold != y).sum()), via_fp32=int((legacy != y).sum()))))
    np.testing.assert_array_equal(gold, got)


if __name__ == "__main__":
    for name in sys.argv[3:]:
        {"edge": adversarial, "w1": lambda: expert(True), "w2": lambda: expert(False)}[name]()
