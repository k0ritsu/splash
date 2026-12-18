"""Sequential, single-request Nano benchmarks on macOS, one JSON line per process.

    python3 dev/benchmarks/nemochonk_long.py --check --verify-weights
    python3 dev/benchmarks/nemochonk_long.py --length 4096 --engine splash
    python3 dev/benchmarks/nemochonk_long.py --lengths 2048 4096 max > results.jsonl

The app supplies Python, MLX and M5 kernels. Its release lacks Nano, so use the
same SHA-pinned oMLX text trunk as dev/m5-prefill/resident/mlx_ops.py. Supply
--source for offline use. The original checkpoint is shared, but oMLX keeps
dense BF16 weights where Splash uses MXFP8. Only the prompt is teacher-forced.
Prefill includes the first greedy ID. Decode times the subsequent N steps.
TTFT includes model setup, excluding process startup, imports and tokenization.
Process RSS and footprint include setup. Metal allocation at exit and MLX
allocator peak are engine-specific counters, not directly interchangeable.
"""

import argparse
import fcntl
import hashlib
import itertools
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RESIDENT = ROOT / "dev/m5-prefill/resident"
sys.path.insert(0, str(RESIDENT))
import mlx_ops as ops  # noqa: E402

sys.path.pop(0)  # Keep resident/code.py from shadowing the stdlib during imports.
GIB = 1 << 30
EOS = 262143
DEFAULT_LENGTHS = [str(1 << i) for i in range(11, 20)] + ["max"]


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def identity(path):
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def checkpoint(model, verify):
    manifest = RESIDENT / "direct/checkpoint.sha256"
    files = {}
    for line in manifest.read_text().splitlines():
        digest, name = line.split()
        path = model / name
        files[path] = identity(path)
        if (verify or name == "params.json") and sha256(path) != digest:
            raise ValueError(f"Unexpected Nano checkpoint: {path}")
    index = model / "consolidated.safetensors.index.json"
    files[index] = identity(index)
    shards = set(model.glob("consolidated-*.safetensors"))
    indexed = set(json.loads(index.read_text())["weight_map"].values())
    if shards != {model / name for name in indexed} or shards != {
        p for p in files if p.suffix == ".safetensors"
    }:
        raise ValueError("Expected the four indexed Nano shards")
    return files


def prompt_cycle(model, prompt):
    if prompt == "repeat":
        return [2599, 9056, 1398, 10188, 1460]
    corpus = ops.APP / "omlx/admin/bench_corpora/code_python.txt"
    with (ops.BENCH / "code.jsonl").open() as log:
        expected = json.loads(next(log))
    if sha256(corpus) != expected["code_sha256"]:
        raise ValueError("Unexpected Code corpus")
    text = "BENCH-2eccef7394ae41ba82775ccdf87394b3 " + corpus.read_text()
    ids = json.loads(
        subprocess.check_output(
            [
                "uv",
                "run",
                ROOT / "server/nemochonk_tokenizer.py",
                "--model",
                model,
                "encode",
                "--bos",
            ],
            input=text,
            text=True,
        )
    )
    if (
        hashlib.sha256(json.dumps(ids[:4096]).encode()).hexdigest()
        != expected["ids_sha256"]
    ):
        raise ValueError("Code prefix differs from the original benchmark")
    return ids[1:]


def mlx_worker(model, work, window, decode):
    sys.path[:0] = [str(work), str(ops.APP), str(ops.SITE)]
    import mlx.core as mx
    import mlx_lm
    from mlx_lm.models.cache import CacheList
    from omlx.patches.m5_gather_qmm import apply_m5_gather_qmm_workaround

    ids = list(map(int, sys.stdin.read().split()))
    params = json.loads((model / "params.json").read_text())
    apply_m5_gather_qmm_workaround()
    if not getattr(mx.gather_qmm, "_omlx_m5_reroute", False):
        raise RuntimeError("oMLX M5 gather unavailable")
    # Avoid retaining hundreds of different KV growth and score buffer sizes.
    mx.set_cache_limit(2 * GIB)
    tokens = mx.array([ids], dtype=mx.int32)
    mx.eval(tokens)
    start = time.perf_counter()
    net = ops.load(model, params)
    cache = net.make_cache()
    mx.clear_cache()
    mx.synchronize()
    prepared = time.perf_counter()

    def greedy(h):
        logits = net._project_logits(h[:, -1:])
        best = mx.argmax(logits, axis=-1).astype(mx.int32)
        token = mx.where(mx.all(mx.isfinite(logits)), best, -1)
        mx.eval(token, [c.state for c in cache])
        value = token.item()
        if value < 0:
            raise RuntimeError("Non-finite MLX logits")
        return token, value

    for pos in range(0, len(ids), window):
        hidden = net.model(tokens[:, pos : pos + window], cache=cache)
        if pos + window < len(ids):
            mx.eval(hidden, [c.state for c in cache])
    token, value = greedy(hidden)
    first = time.perf_counter()
    generated = [value]
    for _ in range(decode):
        token, value = greedy(net.model(token, cache=cache))
        generated.append(value)
    end = time.perf_counter()
    pairs = [c for c in cache if isinstance(c, CacheList)]
    if len(pairs) != params["hybrid_layer_pattern"].count("*") or any(
        c[i].offset != len(ids) + decode for c in pairs for i in (0, 1)
    ):
        raise RuntimeError("Incomplete KV or index cache")
    print(
        json.dumps(
            dict(
                mlx=mx.__version__,
                mlx_lm=mlx_lm.__version__,
                device=mx.device_info(),
                m5_gather=True,
                cache_limit_gib=2,
                effective_window=min(window, len(ids)),
                prefill_chunks=(len(ids) + window - 1) // window,
                setup_s=prepared - start,
                prefill_s=first - prepared,
                decode_s=end - first,
                ids=generated,
                active_gib=mx.get_active_memory() / GIB,
                peak_gib=mx.get_peak_memory() / GIB,
                cache_gib=mx.get_cache_memory() / GIB,
            ),
            allow_nan=False,
        )
    )


def splash_result(stdout, stderr, length, decode):
    phases = re.search(r"resident setup=([\d.]+) prefill=([\d.]+) tokens=(\d+)", stderr)
    stats = re.search(
        r"prompt (\d+) tokens, first token [\d.]+ s incl. load, decode (\d+) tokens in ([\d.]+) s, Metal ([\d.]+) GiB",
        stderr,
    )
    rows = [int(n) for n in re.findall(r"^nano .*?\brows=(\d+)", stderr, re.M)]
    if (
        not phases
        or not stats
        or (int(phases[3]), int(stats[1]), int(stats[2])) != (length, length, decode)
        or sum(rows[:-decode]) != length
        or rows[-decode:] != [1] * decode
    ):
        raise RuntimeError(f"Incomplete Splash resident measurement: {stderr[-1000:]}")
    return dict(
        setup_s=float(phases[1]),
        prefill_s=float(phases[2]),
        decode_s=float(stats[3]),
        metal_gib=float(stats[4]),
        effective_window=max(rows[:-decode]),
        prefill_chunks=len(rows) - decode,
        ids=list(map(int, stdout.split())),
    )


def measure(args, work, engine, prompt, length):
    env = {k: v for k, v in os.environ.items() if not k.startswith("SPLASH_NANO_")}
    env["LC_ALL"] = "C"
    if engine == "splash":
        env.update(
            SPLASH_NANO_RESIDENT="1",
            SPLASH_NANO_PROFILE="1",
            SPLASH_NANO_WINDOW=str(args.window),
        )
        if args.mode != "ordered8":
            env["SPLASH_NANO_" + args.mode.upper()] = "1"
        command = [
            args.binary,
            "generate-native",
            args.model,
            str(args.decode + 1),
            str(EOS),
        ]
    else:
        command = [
            ops.PYTHON,
            "-B",
            "-I",
            Path(__file__).resolve(),
            "_mlx",
            args.model,
            work,
            str(args.window),
            str(args.decode),
        ]
    p = subprocess.run(
        ["/usr/bin/time", "-l", *command],
        env=env,
        input=prompt,
        text=True,
        capture_output=True,
    )
    if p.returncode:
        raise RuntimeError(f"{engine} exited {p.returncode}: {p.stderr[-2000:]}")
    if engine == "splash":
        result = splash_result(p.stdout, p.stderr, length, args.decode)
    else:
        result = json.loads(p.stdout)
    ids = result["ids"]
    if (
        len(ids) != args.decode + 1
        or any(not 0 <= t <= EOS for t in ids)
        or EOS in ids[:-1]
    ):
        raise RuntimeError("Invalid generated IDs or early EOS")
    for key, label in (
        ("peak_rss_gib", "maximum resident set size"),
        ("peak_footprint_gib", "peak memory footprint"),
    ):
        stat = re.search(r"(\d+)\s+" + label, p.stderr)
        if not stat:
            raise RuntimeError(f"Missing /usr/bin/time -l counter: {label}")
        result[key] = int(stat[1]) / GIB
    return dict(
        **result,
        prefill_tps=length / result["prefill_s"],
        decode_tps=args.decode / result["decode_s"],
        ttft_s=result["setup_s"] + result["prefill_s"],
    )


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=Path.home() / "Documents/Strata/Models/NemoChonk-Nano",
    )
    parser.add_argument("--binary", type=Path, default=ROOT / "build/splash")
    parser.add_argument("--engine", choices=("both", "splash", "mlx"), default="both")
    parser.add_argument(
        "--mode", choices=("fast", "ordered8", "adaptive"), default="fast"
    )
    parser.add_argument(
        "--source", type=Path, help="Local mistral_large5 sources matching newer.sha256"
    )
    parser.add_argument(
        "--window",
        type=int,
        default=2048,
        help="Prefill chunk cap. Splash can shrink it to fit its DSA score budget",
    )
    parser.add_argument(
        "--decode", type=int, default=32, help="Decode steps after the first token"
    )
    parser.add_argument("--prompt", choices=("code", "repeat"), default="code")
    parser.add_argument(
        "--lengths",
        "--length",
        nargs="+",
        default=DEFAULT_LENGTHS,
        help="Prompt counts or max",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Prepare and check inputs without importing MLX or running Splash",
    )
    parser.add_argument(
        "--verify-weights",
        action="store_true",
        help="Read and hash all 63 GB once before the sweep",
    )
    args = parser.parse_args()
    args.model = args.model.expanduser().resolve()
    if args.decode < 1 or not 1 <= args.window <= 2048:
        parser.error("Use --decode >= 1 and --window in 1..2048")
    files = checkpoint(args.model, args.verify_weights)
    params = json.loads((args.model / "params.json").read_text())
    # BF16 K, V and one index key per DSA layer, excluding padding and scratch.
    cache_bytes = (
        2
        * params["hybrid_layer_pattern"].count("*")
        * (2 * params["n_kv_heads"] * params["head_dim"] + params["dsa"]["head_dim"])
    )
    limit = params["max_position_embeddings"] - args.decode - 1
    try:
        lengths = [limit if n == "max" else int(n) for n in args.lengths]
    except ValueError:
        parser.error("Expected prompt counts or max")
    if min(lengths) < 1 or max(lengths) > limit:
        parser.error(
            f"Prompt must fit in 1..{limit} tokens including room for generation"
        )
    engines = ["splash", "mlx"] if args.engine == "both" else [args.engine]
    cycle = prompt_cycle(args.model, args.prompt)
    with (
        tempfile.TemporaryDirectory() as tmp,
        open("/tmp/splash-m5-gpu.lock", "a") as lock,
    ):
        work = Path(tmp)
        info = {}
        if "mlx" in engines:
            if not ops.PYTHON.is_file() or not ops.SITE.is_dir():
                parser.error("Expected the oMLX.app Python 3.11 bundle")
            info["mlx"] = dict(revision=ops.prepare(work, False, args.source))
        if "splash" in engines:
            library = args.binary.with_name("splash.metallib")
            files.update({p: identity(p) for p in (args.binary, library)})
            info["splash"] = dict(
                mode=args.mode,
                binary_sha256=sha256(args.binary),
                metallib_sha256=sha256(library),
            )
        if not args.check:
            fcntl.flock(lock, fcntl.LOCK_EX)
        for length in lengths:
            ids = [1, *itertools.islice(itertools.cycle(cycle), length - 1)]
            prompt = " ".join(map(str, ids))
            digest = hashlib.sha256(json.dumps(ids).encode()).hexdigest()
            for engine in engines:
                row = dict(
                    engine=engine,
                    **info[engine],
                    length=length,
                    prompt=args.prompt,
                    prompt_sha256=digest,
                    model=str(args.model),
                    weights_verified=args.verify_weights,
                    window=args.window,
                    decode=args.decode,
                    context=length + args.decode + 1,
                    estimated_kv_index_gib=cache_bytes * (length + args.decode) / GIB,
                )
                try:
                    if args.check:
                        row.update(status="checked")
                    else:
                        row.update(
                            measure(args, work, engine, prompt, length), status="ok"
                        )
                    for path, before in files.items():
                        if identity(path) != before:
                            raise RuntimeError(f"File changed during benchmark: {path}")
                except Exception as exc:
                    print(
                        json.dumps(dict(row, status="error", error=str(exc))),
                        flush=True,
                    )
                    raise
                print(json.dumps(row, allow_nan=False), flush=True)


if __name__ == "__main__":
    if sys.argv[1:2] == ["_mlx"]:
        mlx_worker(
            Path(sys.argv[2]), Path(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
        )
    else:
        main()
