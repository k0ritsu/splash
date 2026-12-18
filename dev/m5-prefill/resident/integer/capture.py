"""Capture the inputs of the first two MPP expert projections on Code-1024."""

import fcntl
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "direct"))
import native

OBSERVER = """        if (d.pipelineName == "nano_mpp16" || d.pipelineName == "nano_w2_fast") {
          static unsigned projection = 0;
          if (++projection <= 2) {
            auto save = [](const char *name, const void *ptr, size_t bytes) {
              auto *f = std::fopen(name, "wb");
              if (!f || std::fwrite(ptr, 1, bytes, f) != bytes || std::fclose(f)) std::abort();
            };
            save(projection == 1 ? "x1.bin" : "x2.bin", d.buffers[0].buffer.contents(),
                 rows * layout::activation * sizeof(uint16_t));
            if (projection == 1) save("ids.bin", ids.contents(), rows * layout::routes * sizeof(uint32_t));
            else {
              // Capture pre-rounding FP32 without disturbing the live BF16 slots.
              auto diagnostic = d;
              const uint32_t k = 4096;
              if (d.pipelineName == "nano_w2_fast") {
                diagnostic.pipelineName = "nano_mpp16";
                diagnostic.bytes.push_back({4, &k, sizeof(k)});
                diagnostic.buffers[2].buffer = storage(rows * layout::activation, "W2 replay");
                (void)gpu.submitCommandAsync({&diagnostic, 1}).wait();
              }
              save("y2.bin", diagnostic.buffers[2].buffer.contents(), rows * layout::activation * sizeof(float));
            }
          }
        }
"""


def capture(work, case):
    work.mkdir(parents=True, exist_ok=True)
    native.build(work, OBSERVER)
    tokens = native.inputs()[case]
    env = {k: v for k, v in os.environ.items() if not k.startswith("SPLASH_NANO_")}
    env.update(
        SPLASH_NANO_RESIDENT="1", SPLASH_NANO_FAST="1", SPLASH_NANO_KERNEL_PROFILE="1"
    )
    with open("/tmp/splash-m5-gpu.lock", "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        subprocess.run(
            [work / "splash", "generate-native", native.MODEL, "1", "262143"],
            cwd=work,
            input=" ".join(map(str, tokens)).encode(),
            env=env,
            check=True,
        )


if __name__ == "__main__":
    capture(Path(sys.argv[1]).resolve(), sys.argv[2] if len(sys.argv) > 2 else "code_python")
