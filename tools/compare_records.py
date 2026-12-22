"""Verify equivalent portable recordings across two runtime installations."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from opensentia import Recording


def compare(left: Path, right: Path) -> dict:
    a, b = (Recording(path) for path in (left, right))
    report = a.verify()
    if report != b.verify() or a.calibration != b.calibration or a.read_receipts != b.read_receipts:
        raise ValueError("Different verification, public calibration or read receipts.")
    digest = hashlib.sha256()
    changed = total = maximum = 0
    for (ta, x), (tb, y) in zip(a, b, strict=True):
        if ta != tb or tuple(x) != tuple(y):
            raise ValueError("Different releases or stream order.")
        for key, row in x.items():
            other = y[key]
            if (
                row.eyes != other.eyes
                or row.timing.tobytes() != other.timing.tobytes()
                or row.values.shape != other.values.shape
                or row.values.dtype != other.values.dtype
            ):
                raise ValueError("Different eyes, timing or signal layout.")
            p, q = (v.values.view(np.uint8) for v in (row, other))
            digest.update(row.timing.tobytes())
            digest.update(p.tobytes())
            changed += int(np.count_nonzero(p != q))
            total += p.size
            maximum = max(maximum, int(np.max(np.abs(p.astype(int) - q))))
    return dict(
        verified=report,
        sha256=digest.hexdigest(),
        payload_bytes=total,
        different_bytes=changed,
        maximum_byte_delta=maximum,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("left", type=Path)
    parser.add_argument("right", type=Path)
    args = parser.parse_args()
    result = compare(args.left, args.right)
    print(json.dumps(result))
    if result["different_bytes"]:
        raise SystemExit(1)
