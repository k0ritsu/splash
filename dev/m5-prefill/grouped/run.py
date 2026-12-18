"""Build the isolated Metal benchmark, capture prefill inputs and run under the shared GPU lock."""

import argparse
import fcntl
import json
import os
import random
import subprocess
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
MODEL = Path.home() / "Documents/Strata/Models/NemoChonk-Nano"
ROWS = 128
STREAM = 3 * 3072
ROW_BYTES = (72 * STREAM + 3072 + 262144) * 4


def gpu_run(command, **kwargs):
    with open("/tmp/splash-m5-gpu.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return subprocess.run(command, check=True, **kwargs)


def build(tmp, wide):
    flags = [
        "-O3",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-Iruntime",
        "-mmacosx-version-min=26.4",
    ]
    if wide:
        flags.append("-DWIDE_WINDOW")
    sources = [HERE / "grouped.metal"] + [
        ROOT / "runtime/metal/kernels/decode" / name
        for name in ("nano_graph.metal", "nano_activation.metal")
    ]
    objects = []
    for source in sources:
        obj = tmp / (source.stem + ".air")
        objects.append(obj)
        subprocess.run(
            [
                "xcrun",
                "-sdk",
                "macosx",
                "metal",
                "-std=metal4.0",
                *flags,
                "-c",
                source,
                "-o",
                obj,
            ],
            cwd=ROOT,
            check=True,
        )
    subprocess.run(
        ["xcrun", "metallib", *objects, "-o", tmp / "grouped.metallib"], check=True
    )
    subprocess.run(
        [
            "xcrun",
            "clang++",
            "-std=c++20",
            "-fobjc-arc",
            *flags,
            HERE / "bench.mm",
            "-framework",
            "Metal",
            "-framework",
            "Foundation",
            "-o",
            tmp / "bench",
        ],
        cwd=ROOT,
        check=True,
    )


def offsets(shard, target):
    with shard.open("rb") as f:
        size = int.from_bytes(f.read(8), "little")
        header = json.loads(f.read(size))

    def tensor(name, dtype, *shape):
        t = header["layers.12." + name]
        if t["dtype"] != dtype or t["shape"] != list(shape):
            raise ValueError(f"unexpected tensor {name}")
        return 8 + size + t["data_offsets"][0]

    values = [
        tensor("shortcut_moe_reader.read_logit", "BF16", 3),
        tensor("shortcut_moe_pre_norm.weight", "BF16", 3072),
        tensor("gate.weight", "BF16", 512, 3072),
        tensor("routed_expert_down_proj.weight", "BF16", 768, 3072),
        tensor("router_biases", "F32", 512),
    ]
    for proj, n, k in [("w1", 4096, 768), ("w2", 768, 4096)]:
        for i in range(512):
            name = f"experts.{i}.{proj}"
            values.append(tensor(name + ".weight", "U8", n, k // 2))
            values.append(tensor(name + ".weight_scale", "U8", n, k // 32))
    target.write_text("\n".join(map(str, values)))


def capture(tmp, model, binary, wide):
    rng = random.Random(42)
    repeat = ([2599, 9056, 1398, 10188, 1460] * ROWS)[: ROWS - 1]
    draws = [rng.randrange(100, 30000) for _ in range(ROWS - 1)]
    prompts = [[1] + repeat, [1] + draws]
    rows = ROWS
    if wide:
        rows = 1024
        corpus = Path(
            "/Applications/oMLX.app/Contents/Resources/omlx/admin/bench_corpora/code_python.txt"
        )
        text = "BENCH-2eccef7394ae41ba82775ccdf87394b3 " + corpus.read_text()[:32000]
        tokens = subprocess.check_output(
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
        prompts = [json.loads(tokens)[:rows]]
    with (tmp / "streams").open("wb") as result:
        for prompt in prompts:
            with tempfile.TemporaryFile(dir=tmp) as trace:
                gpu_run(
                    [binary, "generate-native", model, "1", "262143", "--trace"],
                    input=" ".join(map(str, prompt)).encode(),
                    stdout=trace,
                    env=dict(os.environ, SPLASH_NANO_RESIDENT="1"),
                )
                if trace.tell() != rows * ROW_BYTES:
                    raise RuntimeError("unexpected trace size")
                for i in range(rows):
                    # The shortcut for layer 12 reads the streams after layer 11.
                    trace.seek(i * ROW_BYTES + 11 * STREAM * 4)
                    result.write(trace.read(STREAM * 4))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument("--binary", type=Path, default=ROOT / "build/splash")
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--wide", action="store_true", help="use 1024 Code (Python) tokens"
    )
    parser.add_argument("--samples", type=int, default=12)
    args = parser.parse_args()
    if args.samples < 1:
        parser.error("--samples must be positive")
    with tempfile.TemporaryDirectory() as work:
        tmp = Path(work)
        build(tmp, args.wide)
        shard = args.model.resolve() / "consolidated-00001-of-00004.safetensors"
        offsets(shard, tmp / "offsets")
        capture(tmp, args.model.resolve(), args.binary.resolve(), args.wide)
        data = gpu_run(
            [tmp / "bench", shard, str(args.samples)], cwd=tmp, stdout=subprocess.PIPE
        )
        output = args.output or HERE / ("wide.jsonl" if args.wide else "results.jsonl")
        output.write_bytes(data.stdout)


if __name__ == "__main__":
    main()
