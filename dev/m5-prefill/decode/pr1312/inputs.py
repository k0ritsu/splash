"""Write fixed teacher-forced ID streams from the existing Nano corpora."""

import itertools
import sys
from pathlib import Path

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parents[1] / "resident/direct"))
from native import inputs  # noqa: E402

sys.path.insert(0, str(here.parents[3] / "dev/benchmarks"))
from nemochonk_long import prompt_cycle  # noqa: E402

out = Path(sys.argv[1])
cycle = prompt_cycle(Path.home() / "Documents/Strata/Models/NemoChonk-Nano", "code")
cases = {k: v[:129] for k, v in inputs().items() if k in ("docs", "tools", "prose_en")}
cases["code"] = [1, *itertools.islice(itertools.cycle(cycle), 32864)]
for k, v in cases.items():
    (out / (k + ".ids")).write_text(" ".join(map(str, v)) + "\n")
