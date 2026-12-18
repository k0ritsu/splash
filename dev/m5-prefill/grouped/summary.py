"""Show medians of the GPU measurements and check the numerical results."""

import json
import sys
from pathlib import Path
from statistics import median

source = (
    Path(sys.argv[1])
    if len(sys.argv) > 1
    else Path(__file__).with_name("results.jsonl")
)
cases = [json.loads(line) for line in source.read_text().splitlines()]
methods = ("splash", "ordered8", "mpp16", "scalar16")
checks = ("w1", "w2_same_input", "w2_chain", "sum")
print("Each time block in microseconds, in order:", *methods)
print(
    "case       rows local uniq   g8  g16  |         W1              |         W2              |"
    "        chain            | Splash / ordered8, mpp16"
)
for case in cases:
    assert all(case["ordered8"][k]["different"] == 0 for k in checks)
    assert all(case["mpp16"][k] == case["scalar16"][k] for k in checks)
    summary = [case[k] for k in ("rows", "local", "unique", "tiles8", "tiles16")]
    print(f"{case['case']:<10}", *(f"{v:4d}" for v in summary), end=" | ")
    for stage in ("w1_us", "w2_us", "chain_us"):
        times = [median(case[stage][method]) for method in methods]
        print(*(f"{t:5.0f}" for t in times), end=" | ")
    print(f"{times[0] / times[1]:.2f} {times[0] / times[2]:.2f}")
for check in checks:
    measures = [case["mpp16"][check] for case in cases]
    print(
        check,
        sum(m["different"] for m in measures),
        "/",
        sum(m["count"] for m in measures),
        "max abs",
        max(m["max_abs"] for m in measures),
        "max rel L2",
        max(m["rel_l2"] for m in measures),
    )
for check in ("cpu_w1", "cpu_w2"):
    measures = [case["splash"][check] for case in cases]
    print(
        check,
        sum(m["dots"] for m in measures),
        "dots, max scaled",
        max(m["max_scaled"] for m in measures),
    )
