"""Count exact E4M3FN representability of stored BF16 trunk values without writing weights."""

import json
import sys
from pathlib import Path

import numpy as np

root = Path(sys.argv[1])
print("tensor,values,off_grid,above_range")
for shard in sorted(root.glob("consolidated-*.safetensors")):
    with shard.open("rb") as f:
        header = json.loads(f.read(int.from_bytes(f.read(8), "little")))
        offset = f.tell()
    for name in sorted(header):
        if not (name.startswith("layers.") and name.endswith(".qscale_weight")):
            continue
        key = name.removesuffix(".qscale_weight")
        w, s = header[key + ".weight"], header[name]
        assert w["dtype"] == "BF16" and s["dtype"] == "F32"
        assert w["shape"] == [s["shape"][0], s["shape"][1] * 32]
        bits = np.memmap(
            shard, "<u2", "r", offset + w["data_offsets"][0], shape=tuple(w["shape"])
        )
        scales = np.memmap(
            shard, "<f4", "r", offset + s["data_offsets"][0], shape=tuple(s["shape"])
        )
        assert np.all(np.frexp(scales)[0] == 0.5)
        outside = off = 0
        for i in range(0, len(bits), 256):
            x = ((bits[i : i + 256].astype(np.uint32) & 32767) << 16).view(np.float32)
            x = x.reshape(-1, 32) / scales[i : i + 256].reshape(-1, 1)
            assert np.isfinite(x).all()
            units = np.ldexp(x, np.minimum(9, 4 - np.frexp(x)[1]))
            outside += np.count_nonzero(x > 448)
            off += np.count_nonzero((units != np.floor(units)) | (x > 448))
        print(key, bits.size, off, outside, sep=",")
