"""Build the paired benchmark with the original and revised kernels in one library."""

import subprocess
import sys
from pathlib import Path

out = Path(sys.argv[1]).resolve()
out.mkdir(parents=True, exist_ok=False)
source = Path("runtime/metal/kernels/decode/nano_gemv.metal")
base = subprocess.check_output(["git", "show", f"06973137:{source}"], text=True)
current = source.read_text()
bank = current[
    current.index("// Decode two") : current.index("kernel void nano_bank_gemm")
]
alternate = bank.replace("nano_bank(", "nano_bankP(")
(out / "both.metal").write_text(base + "\nnamespace vP {\n" + alternate + "\n}\n")

model = Path("runtime/model/NemoChonk.mm").read_text()
anchor = "    checkpoint.checkUnchanged();\n  }\n\n  void buildPrefill("
assert model.count(anchor) == 1
model = model.replace(
    anchor,
    """    const auto original = decode.dispatches();
    alternate.assign(original.begin(), original.end());
    for (auto &d : alternate)
      if (d.pipelineName == "nano_bank") d.pipelineName = "vP::nano_bankP";
    gpu.preparePipelines(alternate);
    checkpoint.checkUnchanged();
  }

  std::vector<metal::ComputeDispatch> alternate;

  void buildPrefill(""",
)
anchor = "    auto work = decode.dispatches();\n    if (rows > 1)"
assert model.count(anchor) == 1
model = model.replace(
    anchor,
    """    auto work = decode.dispatches();
    const unsigned block = (stepIndex - 1) / 8;
    if (rows == 1 && ((block ^ (block >> 1) ^ (std::getenv("SWAP") != nullptr)) & 1))
      work = alternate;
    if (rows > 1)""",
)
(out / "cross.mm").write_text(model)


def build(tool, *args):
    subprocess.run(["xcrun", tool, *args], check=True)


flags = ["-O3", "-Wall", "-Wextra", "-Werror", "-Iruntime", "-mmacosx-version-min=26.4"]
build(
    "metal", "-std=metal4.0", *flags, "-c", out / "both.metal", "-o", out / "both.air"
)
objects = [
    Path("build/metal/decode") / p.with_suffix(".air").name
    for p in sorted(source.parent.glob("nano*.metal"))
    if p != source
]
build(
    "metallib",
    "build/metal/shared/residency.air",
    *objects,
    out / "both.air",
    "-o",
    out / "splash.metallib",
)
build(
    "clang++",
    "-std=c++20",
    *flags,
    "-Iruntime/model",
    "-fobjc-arc",
    out / "cross.mm",
    "build/engine/main.o",
    "build/engine/libsplash.a",
    "-framework",
    "Foundation",
    "-framework",
    "Metal",
    "-framework",
    "IOKit",
    "-framework",
    "IOSurface",
    "-o",
    out / "splash",
)
