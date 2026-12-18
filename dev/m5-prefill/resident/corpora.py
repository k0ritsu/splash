"""Compare complete prefill distributions against Ordered8, optionally with a prior binary."""

import argparse
import fcntl
import hashlib
import json
import tempfile
from code import CORPUS, MODEL, ROOT, code_ids, compare, encode, log, run
from pathlib import Path


def tool_calls():
    """Deterministic synthetic OpenAI tool calls with matching local file results."""
    messages = []
    for index, file in enumerate(
        ["runtime/model/NemoChonk.mm", "server/tool_schema.py", "docs/api.md"]
    ):
        lines = (ROOT / file).read_text().splitlines()
        for start in range(0, 60, 10):
            call_id = f"call_{index}_{start}"
            args = {"path": file, "offset": start, "limit": 10}
            messages.extend(
                [
                    {
                        "role": "assistant",
                        "tool_calls": [
                            {
                                "id": call_id,
                                "type": "function",
                                "function": {
                                    "name": "read_file",
                                    "arguments": json.dumps(args),
                                },
                            }
                        ],
                    },
                    {
                        "role": "tool",
                        "tool_call_id": call_id,
                        "content": "\n".join(lines[start : start + 10]),
                    },
                ]
            )
    return json.dumps(messages, ensure_ascii=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=ROOT / "build/splash")
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument(
        "--rows", type=int, default=1024, choices=range(32, 2048), metavar="N"
    )
    parser.add_argument(
        "--corpora",
        nargs="+",
        choices=(
            "code_python",
            "docs",
            "tools",
            "novel_en",
            "novel_ja",
            "novel_ko",
            "prose_en",
        ),
        default=["code_python", "novel_en", "novel_ja", "novel_ko", "prose_en"],
    )
    args = parser.parse_args()
    with (
        tempfile.TemporaryDirectory() as tmp,
        open("/tmp/splash-m5-gpu.lock", "a") as lock,
    ):
        fcntl.flock(lock, fcntl.LOCK_EX)
        ref, test = Path(tmp) / "ordered", Path(tmp) / "candidate"
        for name in args.corpora:
            if name == "code_python":
                ids = code_ids(args.model)
            elif name == "docs":
                ids = encode(
                    args.model, (ROOT / "docs/internals.md").read_text()[:32000]
                )
            elif name == "tools":
                ids = encode(args.model, tool_calls())
            elif name == "prose_en":
                # The standard English prefix is the table of contents.
                text = CORPUS.with_name("novel_en.txt").read_text()
                start = text.index("Call me Ishmael")
                ids = encode(args.model, text[start : start + 32000])
            else:
                ids = encode(
                    args.model, CORPUS.with_name(name + ".txt").read_text()[:32000]
                )
            ids = ids[: args.rows]
            if len(ids) != args.rows:
                raise ValueError(f"{name} too short")
            log(
                corpus=name,
                ids_sha256=hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
            )
            with ref.open("wb") as stream:
                run(args, ids, "ordered", stream)
            if args.baseline:
                previous = argparse.Namespace(model=args.model, binary=args.baseline)
                if name == "code_python":
                    with test.open("wb") as stream:
                        run(previous, ids, "ordered", stream)
                    compare(ref, test, ids, name + "/ordered", exact=True)
                with test.open("wb") as stream:
                    run(previous, ids, "fast", stream)
                compare(ref, test, ids, name + "/baseline")
            with test.open("wb") as stream:
                run(args, ids, "fast", stream)
            compare(ref, test, ids, name + "/fast")


if __name__ == "__main__":
    main()
