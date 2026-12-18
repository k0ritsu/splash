"""Recompute rates from pass totals, including every post-warmup sample."""

import json
import statistics
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent


def read(name):
    for line in (HERE / name).read_text().splitlines():
        yield json.loads(line)


def report(name, passes, work):
    if set(passes) != {0, 1, 2}:
        raise ValueError(f"{name}: missing pass")
    rates = [work * len(passes[i]) / sum(passes[i]) for i in range(3)]
    med = statistics.median(rates)
    spread = (max(rates) - min(rates)) / med
    print(
        f"{name:23s} "
        + " / ".join(f"{r:.2f}" for r in rates)
        + f"  median {med:.2f}  spread {spread:.2%}  {work / med:.3f} ms"
    )


def native(name):
    groups = defaultdict(dict)
    for row in read(name):
        samples = row["wall_gpu_ms"][row["warmups"] :]
        if len(samples) != 9 or row["token"] != 9178:
            raise ValueError(row)
        for channel, values in zip(("wall", "gpu"), zip(*samples)):
            groups[f"{row['variant']} {channel}"][row["run"]] = values
    for label, passes in groups.items():
        report(label, passes, 1024 * 1000)


def mlx(name):
    groups = defaultdict(lambda: defaultdict(dict))
    source = iter(read(name))
    if next(source) != next(read("../../omlx/code.jsonl")):
        raise ValueError("Code prefix has changed")
    for row in source:
        if "mode" not in row:
            continue
        run, sample = map(int, row["run"].split("/"))
        if row["token"] != 9178 or row["length"] != 1024 or row["step"] != 1024:
            raise ValueError(row)
        groups[row["mode"]][run][sample] = row["seconds"] * 1000
    for mode, runs in groups.items():
        if any(set(data) != set(range(-2, 9)) for data in runs.values()):
            raise ValueError("incomplete MLX pass")
        report(
            mode,
            {i: [data[j] for j in range(9)] for i, data in runs.items()},
            1024 * 1000,
        )


def experts():
    groups = defaultdict(dict)
    for row in read("experts.jsonl"):
        samples = row["wall_gpu_us"][row["warmups"] :]
        if len(samples) != 36:
            raise ValueError(row)
        for channel, values in zip(("wall", "gpu"), zip(*samples)):
            label = "compact" if row["candidate"] else "base"
            groups[f"W{row['projection']} {label} {channel}"][row["pass"]] = [
                v / 1000 for v in values
            ]
    for label, passes in groups.items():
        report(label, passes, 1000)


def routes():
    counts = [
        n
        for row in read("routes.jsonl")
        for n, freq in enumerate(row["histogram"])
        for _ in range(freq)
    ]
    if len(counts) != 512 * 28 or sum(counts) != 10240 * 28:
        raise ValueError("missing assignments")
    print("median", statistics.median(counts), "max", max(counts))
    for width in (8, 16, 32, 48, 64, 128):
        tiles = sum((n + width - 1) // width for n in counts)
        print(width, tiles, f"{sum(counts) / (tiles * width):.2%}")


if __name__ == "__main__":
    routes()
    native("cooled.jsonl")
    native("compact.jsonl")
    mlx("mlx.jsonl")
    print("Without inter-request pauses")
    native("continuous.jsonl")
    native("continuous-final.jsonl")
    mlx("mlx-continuous.jsonl")
    print("First expert layer, calls per second")
    experts()
