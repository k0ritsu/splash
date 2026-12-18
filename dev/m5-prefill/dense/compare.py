"""Matched projections with one weight matrix or >384 MiB of rotating weights."""

import fcntl
import subprocess as sp
import tempfile
from pathlib import Path

here = Path(__file__).resolve().parent
runtime = here.parents[2] / "runtime"
with tempfile.TemporaryDirectory() as work:

    def run(*cmd):
        sp.run(cmd, check=True, cwd=work)

    run(
        "xcrun",
        "clang++",
        "-std=c++20",
        "-O3",
        "-fobjc-arc",
        "-I",
        runtime,
        "-framework",
        "Metal",
        "-framework",
        "Foundation",
        here / "compare.mm",
        "-o",
        "compare",
    )
    run(
        "xcrun",
        "metal",
        "-std=metal4.0",
        "-mmacosx-version-min=26.4",
        "-O3",
        "-I",
        runtime,
        runtime / "metal/kernels/decode/nano_gemv.metal",
        "-o",
        "splash.metallib",
    )
    for fmt, a, b in [("bf", "bfloat", "bfloat"), ("mx", "half", "e4")]:
        for m, n, sg in [(8, 32, 1), (32, 64, 2)]:
            run(
                "xcrun",
                "metal",
                "-std=metal4.1",
                "-O3",
                f"-DTM={m}",
                f"-DTN={n}",
                "-DTK=128",
                f"-DSG={sg}",
                f"-DLEFT={a}",
                f"-DRIGHT={b}",
                "-DOUT=float",
                "-DRELAX=false",
                "-DMXA=0",
                f"-DMXB={int(fmt == 'mx')}",
                here / "gemm.metal",
                "-o",
                f"{fmt}{m}.metallib",
            )
    with (
        open("/tmp/splash-m5-gpu.lock", "w") as lock,
        (here / "compare.csv").open("w") as out,
    ):
        fcntl.flock(lock, fcntl.LOCK_EX)
        sp.run(["./compare"], cwd=work, stdout=out, check=True)
