"""Compare two resident Nano builds on a real model.

    python3 dev/tests/nemochonk_batch.py MODEL /tmp/before/splash build/splash

Keep each executable beside its own splash.metallib. The baseline must use
sequential prefill. Tracing covers every prompt row. Ordinary generation
also checks the transition from prefill to single-row decode.
"""

import argparse
import math
import os
import subprocess
from pathlib import Path
from tempfile import TemporaryFile

WIDTH = 3072
RESIDUALS = 72 * 3 * WIDTH
VOCAB = 262144
ROW_BYTES = (RESIDUALS + WIDTH + VOCAB) * 4


def run(binary, model, prompt, limit, output=subprocess.PIPE):
    command = [binary.resolve(), "generate-native", model, str(limit), str(VOCAB - 1)]
    if limit == 1:
        command.append("--trace")
    env = dict(os.environ, SPLASH_NANO_RESIDENT="1")
    env.pop("SPLASH_NANO_PROFILE", None)
    return subprocess.run(
        command,
        input=" ".join(prompt).encode(),
        stdout=output,
        env=env,
        check=True,
    ).stdout


def trace(binary, model, prompt, output):
    run(binary, model, prompt, 1, output)
    expected = len(prompt) * ROW_BYTES
    if output.tell() != expected:
        raise ValueError(
            f"{binary} returned {output.tell()} trace bytes, expected {expected}"
        )
    output.seek(0)


def location(row, index):
    if index < RESIDUALS:
        layer, offset = divmod(index, WIDTH * 3)
        field = f"layer {layer} stream {offset // WIDTH} channel {offset % WIDTH}"
    elif index < RESIDUALS + WIDTH:
        field = f"norm {index - RESIDUALS}"
    else:
        field = f"logit {index - RESIDUALS - WIDTH}"
    return f"row {row} {field}"


def compare(reference, candidate, length):
    reference.seek(0)
    for row in range(length):
        expected, actual = reference.read(ROW_BYTES), candidate.read(ROW_BYTES)
        if expected != actual:
            left, right = memoryview(expected).cast("I"), memoryview(actual).cast("I")
            i = next(i for i, (a, b) in enumerate(zip(left, right)) if a != b)
            raise ValueError(f"{location(row, i)}: {left[i]:08x} != {right[i]:08x}")
        values = memoryview(expected).cast("f")
        if not all(map(math.isfinite, values)):
            i = next(i for i, v in enumerate(values) if not math.isfinite(v))
            raise ValueError(f"non-finite value at {location(row, i)}")
    logits = values[-VOCAB:]
    return max(range(VOCAB), key=logits.__getitem__)


def check(args):
    # A causal baseline supplies all shorter prefixes in one trace.
    tokens = (
        "2599 9056 1398 10188 1460 36 3745 69242 1322 7435 1719 1449 1557 1418 "
        "2358 23665 37 3 140401 30991 41578 122601 184434 84833 24373 2099 1046 4"
    ).split()
    length = max(args.lengths)
    prompt = ["1"] + (tokens * length)[: length - 1]
    limit = args.decode + 1
    with TemporaryFile() as reference:
        trace(args.baseline, args.model, prompt, reference)
        for n in args.lengths:
            prefix = prompt[:n]
            with TemporaryFile() as candidate:
                trace(args.candidate, args.model, prefix, candidate)
                first = compare(reference, candidate, n)
            expected = run(args.baseline, args.model, prefix, limit)
            ids = [int(token) for token in expected.splitlines()]
            if (
                len(ids) != limit
                or ids[0] != first
                or not all(0 <= i < VOCAB for i in ids)
            ):
                raise ValueError(
                    f"length {n}: expected {limit} IDs starting with {first}, got {ids}"
                )
            actual = run(args.candidate, args.model, prefix, limit)
            if actual != expected:
                raise ValueError(f"length {n}: expected {expected!r}, got {actual!r}")
            print(
                f"{n} rows, {n * ROW_BYTES // 4} finite FP32 values and {limit} IDs matched",
                flush=True,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("model", type=Path)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--lengths", type=int, nargs="+", default=[1, 7, 8, 9, 15, 17, 65])
    parser.add_argument(
        "--decode", type=int, default=8, help="steps after the first ID"
    )
    args = parser.parse_args()
    if args.decode < 1 or any(
        n < 1 or n + 1 + args.decode > 1048576 for n in args.lengths
    ):
        parser.error(
            "Use positive lengths and decode steps with room for the first ID in 1048576 tokens"
        )
    check(args)
