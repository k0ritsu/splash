"""Verify every residual, normalization and vocabulary row against the Fast controls."""

import fcntl
import hashlib
import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "direct"))
sys.path.insert(0, str(HERE.parent))
from code import run  # noqa: E402

import native  # noqa: E402


def trace(binary, tokens, window):
    args = SimpleNamespace(binary=binary, model=native.MODEL)
    with tempfile.TemporaryFile() as output:
        run(args, tokens, "fast", trace=output, window=window)
        if output.tell() != len(tokens) * native.WIDTH * 4:
            raise RuntimeError("incomplete trace")
        output.seek(0)
        return hashlib.file_digest(output, "sha256").hexdigest()


def verify(base, candidate):
    cases = native.inputs()
    controls = [
        json.loads(line)
        for line in (HERE.parent / "pairs/traces.jsonl").read_text().splitlines()
    ]
    for row in controls:
        if row["variant"] != "table":
            continue
        tokens = cases[row["case"]][: row["n"]]
        digest = trace(candidate, tokens, row["window"])
        if digest != row["sha256"]:
            raise RuntimeError((row, digest))
        print(json.dumps({**row, "variant": candidate.parent.name}), flush=True)
    # Exercise a partial 128-row tile, a partial band and a short final window.
    for n, window in ((519, 512), (1003, 1003)):
        tokens = cases["code_python"][:n]
        expected = trace(base, tokens, window)
        actual = trace(candidate, tokens, window)
        if actual != expected:
            raise RuntimeError((window, expected, actual))
        print(
            json.dumps(
                dict(
                    case="code_python",
                    n=n,
                    window=window,
                    variant=candidate.parent.name,
                    sha256=actual,
                )
            ),
            flush=True,
        )


if __name__ == "__main__":
    with open("/tmp/splash-m5-gpu.lock", "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        verify(*(Path(p).resolve() for p in sys.argv[1:]))
