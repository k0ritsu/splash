"""Cross-check runtime coverage against the SDK probes and regenerate tables."""

import csv
from collections import defaultdict
from pathlib import Path
from statistics import median

root = Path(__file__).resolve().parent


def read(name):
    with (root / name).open() as f:
        return list(csv.DictReader(f))


names = dict(
    zip(
        "float half bfloat int8_t i4 e4 e5 f4 int".split(),
        "FP32 FP16 BF16 INT8 INT4 E4M3 E5M2 E2M1 INT32".split(),
    )
)
names.update({"mx" + k: "MX" + v for k, v in names.copy().items()})


def key(r):
    return (r["kind"], names[r["a"]], names[r["b"]], names[r["out"]], int(r["relax"]))


def shape(r):
    return tuple(int(r[c]) for c in "mnk")


def tile(r):
    return tuple(int(r[c]) for c in ("tm", "tn", "tk", "sg"))


data = read("results.csv") + read("extra.csv")
repeat = read("repeat.csv")
bridge = read("bridge.csv")
assert len(repeat) == 54 and len(bridge) == 84 and len(read("compare.csv")) == 64
groups = defaultdict(dict)
for r in data:
    if r["kind"] == "stream" or tile(r) not in [(64, 64, 128, 4), (64, 64, 8, 4)]:
        continue
    assert shape(r) not in groups[key(r)]
    groups[key(r)][shape(r)] = r

with (root.parent / "probes/results.tsv").open() as f:
    probes = list(
        csv.DictReader((line for line in f if not line.startswith("#")), delimiter="\t")
    )
expected = {
    ("gemm" if r["api"] == "tensor" else "simd", r["A"], r["B"], r["C"], 0)
    for r in probes
    if r["api"] != "coop" and r["pipeline"] == "ok" and not r["A"].startswith("MXINT")
}
assert set(groups) == expected | {("gemm", "FP32", "FP32", "FP32", 1)}
assert len(probes) == 243 and len(expected) == 70

print("""# Измеренные комбинации на Apple M5 Max

Сгенерировано `python3 dense/summarize.py`. Исходные данные в [основной серии](results.csv),
[дополнительной серии](extra.csv) и [трёх контрольных проходах](repeat.csv).
Полный список отказов компилятора в [матрице SDK](../probes/results.tsv).

Во всех столбцах скорости единица равна 10¹² операций/с, MAC считается за две.
У INT32 это TOPS, у остальных TFLOP/s. E4M3 и E5M2 означают FP8, E2M1 означает FP4.
MX добавляет одну шкалу UE8M0 на 32 значения. Выход C задаёт тип внешнего аккумулятора.
MPP использует 64×64×128, SIMD — 64×64 с фрагментами 8×8. В обоих случаях 4 SIMD-группы.

Пик и средняя скорость за всю серию приведены для 4096³. Повтор — медиана средних
трёх контрольных проходов на 4096³, прочерк означает отсутствие повторной серии.
Остальные скорости — средние по основным сериям. Q64 и Q512 имеют N=4096, K=3072,
M=64 и 512. W1 и W2 имеют M=128 и N×K соответственно 4096×768 и 768×4096.
Ошибка — относительная L2 на выборке для 4096³. Строки с разными типами C
могут различаться и по алгоритму, и по точности. Числа описывают конкретную плитку.

| API | A | B | C | Пик | Средняя | Повтор | 2048³ | Q64 | Q512 | W1 | W2 | Ошибка |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|""")
for ident, rows in sorted(groups.items()):
    kind, a, b, c, relax = ident
    api = ("MPP" if kind == "gemm" else "SIMD") + (" relaxed" if relax else "")
    big = rows[4096, 4096, 4096]
    reps = [
        float(r["sustained"])
        for r in repeat
        if r["kind"] != "stream" and key(r) == ident
    ]
    assert len(reps) in (0, 3)
    speeds = [
        float(big["peak"]),
        float(big["sustained"]),
        median(reps) if reps else None,
    ]
    speeds += [
        float(rows[s]["sustained"])
        for s in [
            (2048,) * 3,
            (64, 4096, 3072),
            (512, 4096, 3072),
            (128, 4096, 768),
            (128, 768, 4096),
        ]
    ]
    print(
        "|",
        " | ".join(
            [
                api,
                a,
                b,
                c,
                *["—" if v is None else f"{v:.2f}" for v in speeds],
                f"{float(big['rel_l2']):.2g}",
            ]
        ),
        "|",
    )

print("""
## MXFP8 E4M3 × MXFP4 E2M1 через преобразования

[Полные замеры](bridge.csv). X расширяется в FP16 или W в MXFP8. Вариант
«готовая W» исключает перекодирование W. Для 4096³ приведены TFLOP/s,
для W1 и W2 — мкс на проекцию, везде медианы. M=8, 32, 128 рассчитаны
плитками с высотой 8, 32 и 64 соответственно. Все выходы FP32.

| Путь | 4096³ | W1/8 | W2/8 | W1/32 | W2/32 | W1/128 | W2/128 |
|---|---:|---:|---:|---:|---:|---:|---:|""")
for method, label in [
    ("expand_x", "X → FP16"),
    ("widen_w", "W → MXFP8"),
    ("cached_w", "Готовая W"),
]:
    grid = {(tile(r)[0], *shape(r)): r for r in bridge if r["kind"] == method}
    assert all(float(r["rel_l2"]) == 0 for r in grid.values())
    vals = [grid[64, 4096, 4096, 4096]["median"]]
    vals += [
        grid[min(64, m), m, n, k]["median_us"]
        for m in (8, 32, 128)
        for n, k in [(4096, 768), (768, 4096)]
    ]
    print("|", label, "|", " | ".join(f"{float(v):.2f}" for v in vals), "|")

print(
    "\n## Плитки TensorOps для N=4096, K=3072\n\nМедианы в 10¹² операций/с. Прочерк означает, что M меньше высоты плитки.\n"
)
print(
    "| A=B | TM×TN×TK | SIMD-групп | 8 | 16 | 32 | 64 | 128 | 256 | 512 | 1024 | 2048 |"
)
print("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
for t in ("half", "bfloat", "int8_t"):
    tiles = defaultdict(dict)
    for r in data:
        if (
            r["kind"] == "gemm"
            and r["a"] == r["b"] == t
            and r["out"] in ("float", "int")
            and shape(r)[1:] == (4096, 3072)
        ):
            tiles[tile(r)][shape(r)[0]] = float(r["median"])
    assert len(tiles) == 8
    for (m, n, k, sg), rates in sorted(tiles.items()):
        print(
            f"| {names[t]} | {m}×{n}×{k} | {sg} |",
            " | ".join(
                f"{rates[i]:.2f}" if i >= m else "—"
                for i in [8, 16, 32, 64, 128, 256, 512, 1024, 2048]
            ),
            "|",
        )
