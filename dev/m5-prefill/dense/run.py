"""Build separate libraries so an unsupported type cannot hide the other results."""

import argparse
import concurrent.futures
import csv
import fcntl
import os
import subprocess as sp
import tempfile
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
mode = parser.add_mutually_exclusive_group()
mode.add_argument(
    "--bridge", action="store_true", help="MXFP8 x MXFP4 via Metal conversions"
)
mode.add_argument(
    "--extra",
    action="store_true",
    help="complete the SDK matrix from probes/results.tsv",
)
mode.add_argument("--repeat", action="store_true", help="interleaved 4096³ controls")
args = parser.parse_args()
os.chdir(Path(__file__).parent)
formats = [
    "float float",
    "half half",
    "bfloat bfloat",
    "int8_t int8_t int",
    "int8_t i4 int",
    "half int8_t",
    "bfloat int8_t",
    "half i4",
    "bfloat i4",
    "half bfloat",
    "float int8_t",
    "int8_t half",
    "int8_t bfloat",
    "half float",
    "float bfloat",
    "half e4",
    "half e5",
    "half f4",
    "e4 e4",
    "e5 e5",
    "f4 f4",
    "mxe4 mxe4",
    "mxe5 mxe5",
    "mxf4 mxf4",
    "half mxe4",
    "half mxe5",
    "half mxf4",
    "mxe4 mxf4",
    "half half half",
    "bfloat bfloat bfloat",
]
base = (64, 64, 128, 4)
jobs = [("gemm", fmt, base, 0) for fmt in formats]
jobs += [("gemm", "float float", base, 1)]
jobs += [("simd", f"{t} {t}", (64, 64, 8, 4), 0) for t in ("float", "half", "bfloat")]
jobs += [
    ("gemm", fmt, tile, 0)
    for fmt in ("half half", "bfloat bfloat", "int8_t int8_t int")
    for tile in [
        (8, 32, 128, 1),
        (16, 64, 128, 1),
        (32, 64, 128, 2),
        (64, 64, 64, 4),
        (64, 128, 128, 4),
        (128, 128, 128, 4),
        (128, 128, 128, 8),
    ]
]
jobs.insert(0, ("stream", "uint uint", (1, 1, 1, 1), 0))


if args.repeat:
    jobs = [
        job
        for job in jobs
        if job[0] == "stream"
        or (
            job[1]
            in (
                "float float",
                "half half",
                "bfloat bfloat",
                "int8_t int8_t int",
                "int8_t i4 int",
                "half i4",
                "e4 e4",
                "e5 e5",
                "f4 f4",
                "half mxe4",
                "half mxf4",
                "mxe4 mxe4",
                "mxf4 mxf4",
            )
            and (job[2] == base or job[0] == "simd")
        )
    ]


if args.extra:
    names = dict(
        zip(
            "FP32 FP16 BF16 INT8 INT4 E4M3 E5M2 E2M1 INT32".split(),
            "float half bfloat int8_t i4 e4 e5 f4 int".split(),
        )
    )
    names.update({"MX" + k: "mx" + v for k, v in names.copy().items()})
    covered = {
        (kind, *fmt.split(), *([] if len(fmt.split()) == 3 else ["float"]))
        for kind, fmt, _, _ in jobs
    }
    jobs = []
    with open("../probes/results.tsv") as f:
        for row in csv.DictReader(
            (line for line in f if not line.startswith("#")), delimiter="\t"
        ):
            # Scaled integer tensors are outside the INT8 / INT4 tests.
            if row["A"].startswith("MXINT"):
                continue
            if row["api"] not in ("tensor", "simd") or row["pipeline"] != "ok":
                continue
            kind = "gemm" if row["api"] == "tensor" else "simd"
            triple = tuple(names[row[k]] for k in "ABC")
            if (kind, *triple) not in covered:
                jobs.append(
                    (
                        kind,
                        " ".join(triple),
                        base if kind == "gemm" else (64, 64, 8, 4),
                        0,
                    )
                )


if args.bridge:
    jobs = [
        (method, "mxe4 mxf4", tile, 0)
        for tile in [(8, 32, 128, 1), (32, 64, 128, 2), base]
        for method in ["expand_x", "widen_w", "cached_w"]
    ]


def compile_job(item):
    index, (source, fmt, tile, relax) = item
    a, b, *out = fmt.split()
    params = [source, a, b, out[0] if out else "float", *tile, relax]
    macros = dict(zip("TM TN TK SG".split(), tile))
    macros.update(
        LEFT=a.removeprefix("mx"),
        RIGHT=b.removeprefix("mx"),
        OUT=params[3],
        MXA=int(a.startswith("mx")),
        MXB=int(b.startswith("mx")),
        RELAX=relax,
    )
    if args.bridge:
        source = "gemm"
        if params[0] == "expand_x":
            macros.update(LEFT="half", MXA=0)
        else:
            macros.update(RIGHT="e4")
    lib = tmp / f"{index}.metallib"
    cmd = [
        "xcrun",
        "metal",
        "-std=metal4.1",
        "-O3",
        f"{source}.metal",
        *(f"-D{k}={v}" for k, v in macros.items()),
        "-o",
        lib,
    ]
    proc = sp.run(cmd, capture_output=True, text=True)
    label = " ".join(map(str, params))
    if proc.returncode:
        if args.bridge or fmt != "mxe4 mxf4":
            raise RuntimeError(proc.stderr)
        reason = next(line for line in proc.stderr.splitlines() if "error:" in line)
        print(label, reason.split("error:")[-1][:250], file=errors)
        return ""
    return f"{lib} {label}\n"


with (
    tempfile.TemporaryDirectory() as work,
    open(
        os.devnull if args.repeat or args.extra or args.bridge else "unsupported.txt",
        "w",
    ) as errors,
):
    tmp = Path(work)
    sp.run(
        [
            "clang++",
            "-std=c++20",
            "-O3",
            "-fobjc-arc",
            "-framework",
            "Metal",
            "-framework",
            "Foundation",
            "bench.mm",
            "-o",
            tmp / "bench",
        ],
        check=True,
    )
    with concurrent.futures.ThreadPoolExecutor(5) as pool:
        libs = list(pool.map(compile_job, enumerate(jobs)))
    manifest = "".join(libs)
    if args.repeat:
        manifest += "".join(reversed(libs)) + "".join(libs[::2] + libs[1::2])
    if args.bridge:
        sp.run(
            [
                "xcrun",
                "metal",
                "-std=metal4.1",
                "-O3",
                "convert.metal",
                "-o",
                tmp / "convert.metallib",
            ],
            check=True,
        )
    with (
        open("/tmp/splash-m5-gpu.lock", "w") as lock,
        open(
            "bridge.csv"
            if args.bridge
            else "repeat.csv"
            if args.repeat
            else "extra.csv"
            if args.extra
            else "results.csv",
            "w",
        ) as output,
    ):
        fcntl.flock(lock, fcntl.LOCK_EX)
        sp.run(
            [tmp / "bench"] + (["--repeat"] if args.repeat else []),
            cwd=tmp,
            input=manifest,
            text=True,
            stdout=output,
            check=True,
        )
