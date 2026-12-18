"""Compare complete sparse score and ordered index dumps from diagnostic builds."""

import json
import sys
from pathlib import Path

import numpy as np


def rows(path):
    with path.open("rb") as f:
        while n := f.read(4):
            length = int.from_bytes(n, "little")
            assert 2048 < length <= 1048576
            scores = np.fromfile(f, "<f4", length)
            ids = np.fromfile(f, "<u4", 2048)
            assert len(ids) == 2048 and (ids[1:] > ids[:-1]).all() and ids[-1] < length
            assert np.isfinite(scores).all()
            yield scores, ids


def compare(left, right):
    count = changed = square = peak = common = samples = 0
    worst = 2048
    for (a, x), (b, y) in zip(rows(left), rows(right), strict=True):
        assert a.shape == b.shape
        delta = a.astype(float) - b
        square += (delta * delta).sum()
        peak = max(peak, abs(delta).max())
        changed += int(np.count_nonzero(delta))
        count += len(delta)
        same = len(np.intersect1d(x, y, assume_unique=True))
        worst = min(worst, same)
        common += same
        samples += 1
    print(
        json.dumps(
            dict(
                reference=left.name,
                candidate=right.name,
                samples=samples,
                scores=count,
                changed=changed,
                rmse=np.sqrt(square / count),
                max_error=peak,
                common=common,
                worst=worst,
            )
        )
    )


for name in sys.argv[2:]:
    compare(Path(sys.argv[1]), Path(name))
