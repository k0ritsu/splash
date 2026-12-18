"""Compile one isolated Metal library per case, then create its compute pipeline."""

import argparse
import csv
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path

HERE = Path(__file__).resolve().parent
XCRUN = ("xcrun", "--sdk", "macosx")
TARGET = "-mmacosx-version-min=27.0"
FLAGS = ("-std=metal4.1", TARGET)
TYPES = {
    "FP32": "float",
    "FP16": "half",
    "BF16": "bfloat",
    "INT8": "int8_t",
    "INT4": "int4b_format",
    "E4M3": "metal_fp8_e4m3_format",
    "E5M2": "metal_fp8_e5m2_format",
    "E2M1": "metal_fp4_e2m1_format",
    "INT32": "int32_t",
    "char": "char",
}
BASE = ("FP32", "FP16", "BF16", "INT8", "INT4", "E4M3", "E5M2", "E2M1")
MX = ("MXE4M3", "MXE5M2", "MXE2M1")
STAGES = ("compile", "link", "load", "function", "pipeline", "archive")


def cases():
    for api in ("tensor", "simd"):
        for a, b in product(BASE, repeat=2):
            integers = a.startswith("INT") and b.startswith("INT")
            yield api, a, b, "INT32" if integers else "FP32"
        for a, b in product(("FP16", "BF16"), repeat=2):
            for c in ("FP16", "BF16"):
                yield api, a, b, c
        for b in BASE[3:]:
            yield api, "FP16", b, "FP16"
            yield api, "BF16", b, "BF16"
        for a, b in product(BASE[5:], repeat=2):
            yield api, a, b, "FP16"
        for b in ("INT8", "INT4"):
            yield api, "INT8", b, "FP32"
    for api in ("tensor", "coop"):
        for a, b in product(MX, repeat=2):
            for c in ("FP16", "FP32"):
                yield api, a, b, c
    yield "coop", "FP16", "FP16", "FP32"
    yield "coop", "INT8", "INT4", "INT32"
    yield "tensor", "char", "char", "INT32"
    for b in MX:
        for a in ("FP16", "BF16", "FP32"):
            yield "tensor", a, b, "FP32"
        yield "tensor", "FP16", b, "FP16"
    for b in ("INT8", "INT4"):
        yield "tensor", "MXINT8", "MX" + b, "FP32"
        yield "tensor", "MXINT8", "MX" + b, "INT32"
        yield "tensor", "char", b, "INT32"


def output(*args):
    return subprocess.check_output(args, text=True).strip()


def diagnostic(log):
    line = next(
        (s.split("error: ", 1)[1] for s in log.splitlines() if "error: " in s), log
    )
    match = re.search(r'static_assert.*?"([^"]+)"', line)
    return match[1] if match else " ".join(line.split())[:300]


def probe(root, case):
    api, a, b, c = case
    folder = root / "-".join(case)
    folder.mkdir()
    flags = [
        f"-DLEFT={TYPES[a.removeprefix('MX')]}",
        f"-DRIGHT={TYPES[b.removeprefix('MX')]}",
        f"-DDEST={TYPES[c]}",
    ]
    source = "simd.metal" if api == "simd" else "tensor.metal"
    if api != "simd":
        flags.append(f"-DCOOPERATIVE={int(api == 'coop')}")
        for name, value in (("A", a), ("B", b)):
            kind = "Scaled" if value.startswith("MX") else "Plain"
            flags.append(f"-D{name}_TENSOR={kind}")
    air, lib, archive = (folder / f"probe.{ext}" for ext in ("air", "metallib", "bin"))
    commands = {
        "compile": [*XCRUN, "metal", *FLAGS, *flags, "-c", source, "-o", air],
        "link": [*XCRUN, "metallib", air, "-o", lib],
        "pipeline": [root / "pipeline", lib, archive],
    }
    limits = ["-"] * 3
    symbol = archs = "-"
    for stage, cmd in commands.items():
        result = subprocess.run(cmd, cwd=HERE, capture_output=True, text=True)
        (folder / f"{stage}.log").write_text(result.stderr)
        if stage == "pipeline":
            lines = result.stdout.splitlines()
            if result.returncode and lines:
                stage = lines.pop()
            if lines:
                limits = lines[0].split()
        if result.returncode:
            error = result.stderr
            if stage not in STAGES or result.returncode < 0:
                raise RuntimeError(f"{case}: {result.stderr}")
            pos = STAGES.index(stage)
            status = ["ok"] * pos + ["fail"] + ["-"] * (len(STAGES) - pos - 1)
            return [*case, *status, *limits, archs, symbol, diagnostic(error)]
        if stage == "compile":
            names = output(*XCRUN, "metal-nm", air)
            symbol = next(
                (
                    s.split()[-1]
                    for s in names.splitlines()
                    if "matmul2d_op_run" in s or "8x8_multiply_accumulate" in s
                ),
                "-",
            )
    archs = output(*XCRUN, "metal-lipo", "-archs", archive)
    return [*case, *(["ok"] * len(STAGES)), *limits, archs, symbol, "-"]


def run(root):
    helper = root / "pipeline"
    subprocess.run(
        [
            *XCRUN,
            "clang",
            "-fobjc-arc",
            TARGET,
            "-framework",
            "Metal",
            "-framework",
            "Foundation",
            HERE / "pipeline.m",
            "-o",
            helper,
        ],
        check=True,
    )
    print(
        "#",
        output("sw_vers", "-productVersion"),
        output("sw_vers", "-buildVersion"),
        output("xcodebuild", "-version").replace("\n", " "),
        "SDK",
        output(*XCRUN, "--show-sdk-version"),
    )
    print("#", output(*XCRUN, "metal", "--version").splitlines()[0], *FLAGS)
    print("#", output(helper))
    writer = csv.writer(sys.stdout, delimiter="\t", lineterminator="\n")
    writer.writerow(
        [
            "api",
            "A",
            "B",
            "C",
            *STAGES,
            "width",
            "max_threads",
            "static_bytes",
            "archs",
            "air_symbol",
            "diagnostic",
        ]
    )
    controls = set()
    with ThreadPoolExecutor(max_workers=4) as pool:
        for row in pool.map(lambda case: probe(root, case), cases()):
            writer.writerow(row)
            if (
                row[1:4] == ["FP16", "FP16", "FP32"]
                and row[4 + STAGES.index("archive")] == "ok"
            ):
                controls.add(row[0])
    if controls != {"tensor", "coop", "simd"}:
        sys.exit("FP16 × FP16 → FP32 control failed, check toolchain and device")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--keep", type=Path, help="new directory for binaries and logs")
    args = parser.parse_args()
    if args.keep:
        args.keep.mkdir()
        run(args.keep.resolve())
    else:
        with tempfile.TemporaryDirectory() as work:
            run(Path(work))
