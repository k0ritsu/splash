"""Save the two real banks for replay and summarize all 28 Code routing maps."""

import fcntl
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "direct"))
import native

OBSERVER = """
        if (d.pipelineName == "nano_mpp16" || d.pipelineName == "nano_w2_fast") {
          static unsigned projection = 0;
          auto save = [](const char *name, const void *ptr, size_t bytes, const char *mode = "wb") {
            auto f = std::fopen(name, mode);
            if (!f || std::fwrite(ptr, 1, bytes, f) != bytes || std::fclose(f)) std::abort();
          };
          if (++projection % 2)
            save("routes.bin", ids.contents(), rows * layout::routes * 4, "ab");
          if (projection <= 2) {
            save(projection == 1 ? "w1.bin" : "w2.bin", d.buffers[1].buffer.contents(), 512 * expertBytes);
            save(projection == 1 ? "x1.bin" : "x2.bin", d.buffers[0].buffer.contents(),
                 rows * layout::activation * sizeof(uint16_t));
            if (projection == 1) save("ids.bin", ids.contents(), rows * layout::routes * 4);
          }
        }
"""


def capture(work):
    work.mkdir(parents=True, exist_ok=True)
    native.build(work, OBSERVER)
    (work / "routes.bin").write_bytes(b"")
    env = {k: v for k, v in os.environ.items() if not k.startswith("SPLASH_NANO_")}
    env.update(
        SPLASH_NANO_RESIDENT="1", SPLASH_NANO_FAST="1", SPLASH_NANO_KERNEL_PROFILE="1"
    )
    tokens = native.code_ids(native.MODEL)[:1024]
    with open("/tmp/splash-m5-gpu.lock", "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        output = subprocess.check_output(
            [work / "splash", "generate-native", native.MODEL, "1", "262143"],
            cwd=work,
            input=" ".join(map(str, tokens)),
            text=True,
            env=env,
        )
        if int(output) != 9178:
            raise RuntimeError(output)


def summarize(work):
    routes = np.fromfile(work / "routes.bin", "<u4").reshape(28, 10240)
    for layer, ids in enumerate(routes):
        counts = np.bincount(ids, minlength=512)
        if len(counts) != 512:
            raise ValueError("invalid expert index")
        print(json.dumps(dict(ordinal=layer, histogram=np.bincount(counts).tolist())))


if __name__ == "__main__":
    work = Path(sys.argv[1]).resolve()
    if "--summary-only" not in sys.argv:
        capture(work)
    summarize(work)
