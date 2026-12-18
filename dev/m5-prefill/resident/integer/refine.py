"""Pack the first W2 bank, then check all W2 outputs against FP64."""

import json
import sys
from pathlib import Path

import numpy as np
from study import E2M1, MODEL, ROUTES, ROWS, STRIDE, Bank, bf16


def pack(work):
    bank = Bank(MODEL)
    with (work / "bank.bin").open("wb") as stream:
        for i in range(512):
            key = f"layers.5.experts.{i}.w2"
            bank.read(key + ".weight", (768, 2048)).tofile(stream)
            e = bank.read(key + ".weight_scale", (768, 128))
            assert 2 <= e.min() <= e.max() <= 252
            e.tofile(stream)


def check(work):
    bank = np.memmap(work / "bank.bin", "u1", "r").reshape(512, -1)
    ids = np.fromfile(work / "ids.bin", "<u4")
    x = np.memmap(work / "x2.bin", "<u2", "r").reshape(-1, 4096)
    y = np.memmap(work / "y2.bin", "<f4", "r").reshape(ROWS, STRIDE)
    y = y[:, : ROUTES * 768].reshape(-1, 768)
    dist = abs((y.view("u4") & 65535).astype("i4") - 32768)
    gold = np.empty(y.shape, dtype="u4")
    for expert in range(512):
        rows = np.flatnonzero(ids == expert)
        if not len(rows):
            continue
        q = bank[expert, : 768 * 2048].reshape(768, 2048)
        e = bank[expert, 768 * 2048 :].reshape(768, 128)
        w = E2M1[np.stack((q & 15, q >> 4), axis=-1)].reshape(-1, 128, 32)
        w = np.ldexp(w.astype("f8"), e[..., None].astype(int) - 128)
        a = (x[rows].astype("u4") << 16).view("f4")
        gold[rows] = bf16(a.astype("f8") @ w.reshape(-1, 4096).T)
    for mode in ("ordered", "fast", "adaptive", "mlx", "omlx"):
        v = np.fromfile(work / f"{mode}.bin", "<f4").reshape(y.shape)
        assert np.isfinite(v).all()
        if mode == "fast":
            assert np.array_equal(v, y)
        if mode == "adaptive":
            assert np.array_equal(
                v, np.fromfile(work / "out126.bin", "<f4").reshape(y.shape)
            )
        rounded = bf16(v)
        error = (rounded << 16).view("f4").astype(float) - (gold << 16).view("f4")
        print(
            json.dumps(
                dict(
                    mode=mode,
                    checked=gold.size,
                    different_bf16=int((rounded != gold).sum()),
                    rmse=float(np.sqrt((error**2).mean())),
                    max_abs=float(abs(error).max()),
                )
            )
        )
    bad = bf16(y) != gold
    midpoint = ((y.view("u4") & 0xFFFF0000) | 32768).view("f4")
    for band in (0, 4, 16, 64, 126, 124):
        selected = (
            dist <= band
            if band < 100
            else (dist <= 4) | (abs(y - midpoint) <= 2.0 ** (100 - band))
        )
        out = np.fromfile(work / f"out{band}.bin", "<f4").reshape(y.shape)
        assert np.isfinite(out).all() and np.all((out == y) | selected)
        error = bf16(out) != gold
        print(
            json.dumps(
                dict(
                    band=band,
                    checked=gold.size,
                    selected=int(selected.sum()),
                    initial=int(bad.sum()),
                    remaining=int(error.sum()),
                    introduced=int((error & ~bad).sum()),
                )
            )
        )


if __name__ == "__main__":
    {"pack": pack, "check": check}[sys.argv[1]](Path(sys.argv[2]))
