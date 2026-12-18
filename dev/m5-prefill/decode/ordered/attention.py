"""Generate controlled variants of the production sparse attention loop."""

import sys
from pathlib import Path

src = Path("runtime/metal/kernels/decode/nano_graph.metal").read_text()
kernel = src[
    src.index("kernel void nano_attention(") : src.index("kernel void nano_snapshot(")
]
assert kernel.count("const uint4 key = keys[t * 16 + j];") == 1
for mode in ("shared", "prefetch"):
    variant = kernel.replace("nano_attention(", "nano_attention_" + mode + "(")
    if mode == "shared":
        variant = variant.replace(
            "  threadgroup float weights[2048]",
            """  threadgroup uint4 indices[512];
  if (position[0] + row >= 2048) {
    auto keys = reinterpret_cast<device const uint4 *>(selected + row * 2048);
    indices[lane] = keys[lane];
    indices[lane + 256] = keys[lane + 256];
  }
  threadgroup float weights[2048]""",
        )
        variant = variant.replace(
            "    auto keys = reinterpret_cast<device const uint4 *>(selected + row * 2048);\n    for (uint t",
            "    auto keys = indices;\n    for (uint t",
        )
    else:
        variant = variant.replace(
            "      y *= scales[t];\n      total *= scales[t];\n#pragma unroll 8",
            """      uint4 gathered[16];
#pragma unroll
      for (uint j = 0; j < 16; ++j) gathered[j] = keys[t * 16 + j];
      y *= scales[t];
      total *= scales[t];
#pragma unroll 8""",
        ).replace(
            "const uint4 key = keys[t * 16 + j];", "const uint4 key = gathered[j];"
        )
    src += "\n" + variant
Path(sys.argv[1]).write_text(src)
