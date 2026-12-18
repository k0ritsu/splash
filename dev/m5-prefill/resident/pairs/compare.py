"""Interleave Code timings and compare Fast traces on the fixed direct-study inputs."""

import fcntl
import hashlib
import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "direct"))
from code import run

import native


def compare(base, candidate, work):
    bins = {"base": base, "table": candidate}
    cases = native.inputs()
    work.mkdir(parents=True, exist_ok=True)
    with (work / "code.jsonl").open("w") as log:
        for mode in ["base", "table", "table", "base"] * 2 + ["base", "table"]:
            args = SimpleNamespace(binary=bins[mode], model=native.MODEL)
            seconds, ids = run(args, cases["code_python"], "fast")
            print(
                json.dumps(
                    dict(
                        variant=mode, seconds=seconds, tps=1024 / seconds, token=ids[0]
                    )
                ),
                file=log,
                flush=True,
            )
    with (work / "traces.jsonl").open("w") as log:
        for case in ("code_python", "docs", "tools", "prose_en"):
            for n, window in (
                [(1024, 1024), (137, 53)] if case == "code_python" else [(1024, 1024)]
            ):
                for mode, binary in bins.items():
                    args = SimpleNamespace(binary=binary, model=native.MODEL)
                    with tempfile.TemporaryFile(dir=work) as trace:
                        run(args, cases[case][:n], "fast", trace=trace, window=window)
                        assert trace.tell() == n * native.WIDTH * 4
                        trace.seek(0)
                        digest = hashlib.file_digest(trace, "sha256").hexdigest()
                    print(
                        json.dumps(
                            dict(
                                case=case,
                                n=n,
                                window=window,
                                variant=mode,
                                sha256=digest,
                            )
                        ),
                        file=log,
                        flush=True,
                    )


if __name__ == "__main__":
    with open("/tmp/splash-m5-gpu.lock", "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        compare(*(Path(p).resolve() for p in sys.argv[1:]))
