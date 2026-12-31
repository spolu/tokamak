"""Verify single-node electron temperature budget at the upper limiter corner."""

import argparse
import csv
import hashlib
import io
import subprocess
from pathlib import Path

import numpy as np

from gyrofluid import inputs, response
from gyrofluid.spatial import cases, panel, run


def calculate(root, source, binaries, out):
    inputs.guard(root, out, binaries, source, Path(__file__).parent)
    record = []
    for key, (g, _, _, f, _, _) in panel.origins(root):
        sid, ny, tag, arm = key
        if sid != "00222":
            continue
        origin = source / (run.stem(key) + ".bin")
        inputs.guard(origin, out)
        if run.digest(origin) != hashlib.sha256(cases.packet(g, f)).hexdigest():
            raise ValueError("wrong initial state")
        rows = list(
            csv.DictReader(
                io.StringIO(
                    subprocess.check_output(
                        [binaries / f"thermal{ny}", origin], text=True, timeout=30
                    )
                )
            )
        )
        for k in ("4", "6"):
            by_order = [x for x in rows if x["moments"] == k]
            if len(by_order) != 10:
                raise ValueError("incomplete budget")
            (total,) = [x for x in by_order if x["component"] == "total"]
            for name in ("energy", "flow", "density", "rate_per_us"):
                np.testing.assert_allclose(
                    sum(float(r[name]) for r in by_order), 2 * float(total[name]), atol=2.0e-10
                )
            for row in by_order:
                np.testing.assert_allclose(
                    sum(float(row[v]) for v in ("energy", "flow", "density")),
                    float(row["rate_per_us"]),
                    atol=2.0e-10,
                )
        record.extend({"run": sid, "ny": ny, "frame": tag, "arm": arm, **r} for r in rows)
    response.output(out, {"thermal": record})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "source", "bin", "out"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    calculate(args.root, args.source, args.bin, args.out)
