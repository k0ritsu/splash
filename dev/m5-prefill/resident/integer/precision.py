"""Compare the captured W2 with FP32 reduction strategies on identical inputs."""

import json
import sys
from pathlib import Path

import numpy as np
from study import E2M1, MODEL, ROUTES, ROWS, SEED, STRIDE, Bank, bf16


def evaluate(work):
    bank = Bank(MODEL)
    ids = np.fromfile(work / "ids.bin", "<u4")
    x = np.memmap(work / "x2.bin", "<u2", "r").reshape(-1, 4096)
    y = np.memmap(work / "y2.bin", "<f4", "r").reshape(ROWS, STRIDE)
    y = y[:, : ROUTES * 768].reshape(-1, 768)
    rng = np.random.default_rng(SEED)
    parts = []
    for expert in range(512):
        rows = np.flatnonzero(ids == expert)
        if not len(rows):
            continue
        key = f"layers.5.experts.{expert}.w2"
        cols = rng.choice(768, 32, replace=False)
        codes = bank.read(key + ".weight", (768, 2048))[cols]
        e = bank.read(key + ".weight_scale", (768, 128))[cols]
        w = E2M1[np.stack((codes & 15, codes >> 4), axis=-1)].reshape(-1, 128, 32)
        weights = np.ldexp(w.astype("f8"), e[..., None].astype(int) - 128)
        inputs = (x[rows].astype("u4") << 16).view("f4").reshape(-1, 128, 32)
        blocks = np.einsum("ibk,jbk->ijb", inputs.astype("f8"), weights)
        ref = blocks.sum(axis=-1)
        got = y[rows[:, None], cols]
        # Simulate one rounded FP32 update per K32 on independent chains.
        variants = [ref, got]
        for chains in (1, 2, 4, 8):
            acc = np.zeros((*ref.shape, chains), dtype="f4")
            for k in range(0, 128, chains):
                acc[:] = acc + blocks[..., k : k + chains]
            while acc.shape[-1] > 1:
                acc = acc[..., ::2] + acc[..., 1::2]
            variants.append(acc[..., 0])
        parts.append(np.stack(variants).reshape(len(variants), -1))
    ref, *results = np.concatenate(parts, axis=1)
    assert len(ref) == ROWS * ROUTES * 32 and np.isfinite(results).all()
    for mode, value in zip(
        ["gpu", "sim1", "sim2", "sim4", "sim8"], results, strict=True
    ):
        bad = bf16(value) != bf16(ref)
        distance = abs((value.astype("f4").view("u4") & 65535).astype(int) - 32768)
        print(
            json.dumps(
                dict(
                    mode=mode,
                    dots=len(ref),
                    relative_l2=float(
                        np.sqrt(np.sum((value - ref) ** 2) / np.sum(ref**2))
                    ),
                    different_bf16=int(bad.sum()),
                    bands=[
                        dict(
                            ulp=w,
                            recalc=int((distance <= w).sum()),
                            missed=int((bad & (distance > w)).sum()),
                        )
                        for w in (0, 4, 16, 64, 256)
                    ],
                )
            )
        )


if __name__ == "__main__":
    evaluate(Path(sys.argv[1]))
