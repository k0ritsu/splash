"""Reproduce the Code prefix, check full resident traces and time fresh processes."""

import argparse
import fcntl
import hashlib
import json
import math
import os
import re
import subprocess
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
MODEL = Path.home() / "Documents/Strata/Models/NemoChonk-Nano"
CORPUS = Path(
    "/Applications/oMLX.app/Contents/Resources/omlx/admin/bench_corpora/code_python.txt"
)
VOCAB = 262144
WIDTH = 72 * 9216 + 3072 + VOCAB
MODES = {
    "local": {"WINDOW": "8"},
    "ordered": {},
    "tensor": {"TENSOR": "1"},
    "mpp": {"MPP": "1"},
    "fast": {"FAST": "1"},
}


def encode(model, text):
    return json.loads(
        subprocess.check_output(
            [
                "uv",
                "run",
                ROOT / "server/nemochonk_tokenizer.py",
                "--model",
                model,
                "encode",
                "--bos",
            ],
            input=text,
            text=True,
        )
    )


def code_ids(model):
    text = "BENCH-2eccef7394ae41ba82775ccdf87394b3 " + CORPUS.read_text()[:32000]
    ids = encode(model, text)[:4096]
    with (HERE.parent / "omlx/code.jsonl").open() as log:
        expected = json.loads(next(log))
    if (
        hashlib.sha256(CORPUS.read_bytes()).hexdigest() != expected["code_sha256"]
        or hashlib.sha256(json.dumps(ids).encode()).hexdigest()
        != expected["ids_sha256"]
    ):
        raise ValueError("Code corpus or tokenizer differs from the MLX run")
    return ids


def log(**fields):
    print(json.dumps(fields, allow_nan=False), flush=True)


def run(args, ids, mode, trace=None, window=None, limit=1):
    settings = dict(RESIDENT="1", PROFILE="1", **MODES[mode])
    if window:
        settings["WINDOW"] = str(window)
    env = {k: v for k, v in os.environ.items() if not k.startswith("SPLASH_NANO_")}
    env.update({"SPLASH_NANO_" + k: v for k, v in settings.items()})
    cmd = [args.binary, "generate-native", args.model, str(limit), "262143"]
    if trace is not None:
        cmd.append("--trace")
    p = subprocess.run(
        cmd,
        input=" ".join(map(str, ids)),
        text=True,
        env=env,
        stdout=trace or subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    if p.returncode:
        raise RuntimeError(p.stderr)
    seconds = float(re.search(r"resident setup=\S+ prefill=(\S+)", p.stderr)[1])
    if trace is None:
        return seconds, list(map(int, p.stdout.split()))


def compare(reference, candidate, ids, mode, exact=False):
    def read(path):
        return np.memmap(path, dtype="<f4", mode="r").reshape(-1, WIDTH)[: len(ids)]

    a, b = read(reference), read(candidate)
    if len(a) != len(ids) or len(b) != len(ids):
        raise ValueError("incomplete trace")
    same = True
    agree = 0
    peak = squared = 0.0
    losses = np.zeros(2)
    kl, tv, cosine = [], [], []
    for i, (left, right) in enumerate(zip(a, b, strict=True)):
        if not np.isfinite(left).all() or not np.isfinite(right).all():
            raise ValueError(f"nonfinite trace at row {i}")
        if not np.array_equal(left.view("u4"), right.view("u4")):
            same = False
            if exact:
                first = np.flatnonzero(left.view("u4") != right.view("u4"))[0]
                raise ValueError(f"{mode} first mismatch at row {i}, float {first}")
        x, y = left[-VOCAB:], right[-VOCAB:]
        agree += int(x.argmax() == y.argmax())
        diff = x.astype(float) - y
        peak = max(peak, float(np.abs(diff).max()))
        squared += (diff * diff).sum()
        logits = np.array([x, y], dtype=float)
        cosine.append(
            np.sum(logits[0] * logits[1]) / np.linalg.norm(logits, axis=1).prod()
        )
        lp = logits - logits.max(axis=1, keepdims=True)
        lp -= np.log(np.exp(lp).sum(axis=1, keepdims=True))
        p, q = np.exp(lp)
        kl.append(np.sum(p * (lp[0] - lp[1])))
        tv.append(np.abs(p - q).sum() / 2)
        if i + 1 < len(ids):
            losses -= lp[:, ids[i + 1]]
    worst = int(np.argmax(tv))
    nll = losses / (len(ids) - 1)
    log(
        mode=mode,
        rows=len(ids),
        bitwise=same,
        top1_matches=agree,
        final_id=int(y.argmax()),
        max_abs=peak,
        rmse=math.sqrt(squared / (len(ids) * VOCAB)),
        min_logit_cosine=min(cosine),
        mean_kl=np.mean(kl),
        mean_tv=np.mean(tv),
        p95_tv=np.percentile(tv, 95),
        max_tv=tv[worst],
        max_tv_row=worst,
        max_tv_top1=[int(z[worst, -VOCAB:].argmax()) for z in (a, b)],
        tv_above_025=int(np.count_nonzero(np.array(tv) > 0.25)),
        tv_above_05=int(np.count_nonzero(np.array(tv) > 0.5)),
        reference_nll=nll[0],
        reference_perplexity=math.exp(nll[0]),
        nll=nll[1],
        perplexity=math.exp(nll[1]),
    )


def compare_oracle(archive, trace, mode):
    """Report the same layer and logit cosines as nemochonk_reference.check_native."""
    with np.load(archive) as expected:
        rows = expected["norm"].shape[0]
        native = np.memmap(trace, dtype="<f4", mode="r").reshape(-1, WIDTH)[:rows]
        offset = 0
        minima = []
        for name in [f"layer.{i}" for i in range(72)] + ["norm", "logits"]:
            y = expected[name].reshape(rows, -1).astype(float)
            x = native[:, offset : offset + y.shape[1]].astype(float)
            offset += y.shape[1]
            cos = (x * y).sum(1) / (
                np.linalg.norm(x, axis=1) * np.linalg.norm(y, axis=1)
            )
            minima.append(float(cos.min()))
        log(
            oracle="PyTorch",
            mode=mode,
            rows=rows,
            min_layer_cosine=min(minima[:-2]),
            min_norm_cosine=minima[-2],
            min_logit_cosine=minima[-1],
            median_logit_cosine=float(np.median(cos)),
            top1_matches=int((x.argmax(1) == y.argmax(1)).sum()),
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--binary", type=Path, default=ROOT / "build/splash")
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument(
        "--modes", choices=MODES, nargs="+", default=["ordered", "fast"]
    )
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--quality", action="store_true")
    parser.add_argument("--edges", action="store_true")
    parser.add_argument(
        "--oracle", type=Path, help="PyTorch NPZ for a prefix of the same Code IDs"
    )
    parser.add_argument("--boundary", action="store_true")
    parser.add_argument("--fast-windows", action="store_true")
    args = parser.parse_args()
    if args.oracle and not args.quality:
        parser.error("--oracle requires --quality")
    full = code_ids(args.model)
    ids = full[:1024]
    with (
        open("/tmp/splash-m5-gpu.lock", "w") as lock,
        tempfile.TemporaryDirectory() as tmp,
    ):
        fcntl.flock(lock, fcntl.LOCK_EX)
        for i in range(args.runs):
            for mode in args.modes:
                seconds, tokens = run(args, ids, mode)
                log(
                    mode=mode,
                    run=i,
                    rows=len(ids),
                    seconds=seconds,
                    tps=len(ids) / seconds,
                    token=tokens[0],
                )
        if args.fast_windows:
            # Exercise the eight-way convolution partition and carried GDP
            # state on uneven partitions, including a sub-32-row last chunk.
            ref, test = Path(tmp) / "ordered", Path(tmp) / "fast"
            prefix = ids[:137]
            with ref.open("wb") as stream:
                run(args, prefix, "ordered", stream)
            for window in (32, 33, 65, 137):
                with test.open("wb") as stream:
                    run(args, prefix, "fast", stream, window)
                compare(ref, test, prefix, f"fast-window-{window}")
        if args.boundary:
            longest = full[:2047]
            expected = run(args, longest, "local")[1]
            actual = run(args, longest, "ordered")[1]
            if actual != expected:
                raise ValueError("context boundary differs")
            log(rows=len(longest), exact_id=actual[0], local_id=expected[0])
            # Use two unaligned windows and a short tail. Check that the
            # trace and last-row-only head agree on the final prediction.
            prefix = ids[:73]
            path = Path(tmp) / "tail"
            with path.open("wb") as stream:
                run(args, prefix, "fast", stream, window=33)
            logits = np.memmap(path, dtype="<f4", mode="r").reshape(len(prefix), WIDTH)[
                :, -VOCAB:
            ]
            actual = run(args, prefix, "fast", window=33)[1]
            if not np.isfinite(logits).all() or int(logits[-1].argmax()) != actual[0]:
                raise ValueError("TensorOps tail or last-row head differs")
            log(rows=len(prefix), window=33, fast_id=actual[0])
        if not (args.quality or args.edges):
            return
        ref, test = Path(tmp) / "local", Path(tmp) / "candidate"
        with ref.open("wb") as stream:
            run(args, ids, "local", stream)
        if args.quality:
            for mode in args.modes:
                with test.open("wb") as stream:
                    run(args, ids, mode, stream)
                compare(ref, test, ids, mode, exact=mode in ("local", "ordered"))
                if args.oracle:
                    compare_oracle(args.oracle, test, mode)
        if args.edges:
            for length, window in [(9, 9), (33, 32), (67, 33), (73, 34), (127, 65)]:
                with test.open("wb") as stream:
                    run(args, ids[:length], "ordered", stream, window)
                compare(ref, test, ids[:length], f"window-{window}", exact=True)
            expected = run(args, ids, "local", limit=32)[1]
            actual = run(args, ids, "ordered", limit=32)[1]
            if actual != expected:
                raise ValueError("greedy continuation differs")
            log(greedy_matches=len(actual), tokens=actual)


if __name__ == "__main__":
    main()
