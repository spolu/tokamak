"""Paired limiter-end temperature derivatives: matched charge, state and numerical transfer."""

import argparse
import csv
import hashlib
import io
import subprocess
from pathlib import Path

import numpy as np

from gyrofluid import inputs, response
from gyrofluid.limiter import panel, run
from gyrofluid.spatial import cases


def calculate(root, source, binaries, out):
    inputs.guard(root, out, binaries, source, Path(__file__).parent)
    record = []
    # Only the three unchanged PT starts can directly compare the same
    # positive native point with the previous all-DG ledger.
    for key, (g, _, _, f, _, _) in panel.origins(root):
        sid, ny, tag, arm = key
        if sid != "00222" or arm != "native":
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
        for side in ("-1", "1"):
            for weighted in ("0", "1"):
                low = []
                for k in ("4", "6"):
                    group = [
                        x
                        for x in rows
                        if (x["moments"], x["side"], x["weighted"]) == (k, side, weighted)
                    ]
                    if len(group) != 10:
                        raise ValueError("incomplete budget")
                    (total,) = [x for x in group if x["component"] == "total"]
                    for name in ("energy", "flow", "density", "rate_per_us"):
                        np.testing.assert_allclose(
                            sum(float(r[name]) for r in group), 2 * float(total[name]), atol=2.0e-10
                        )
                    for row in group:
                        np.testing.assert_allclose(
                            sum(float(row[v]) for v in ("energy", "flow", "density")),
                            float(row["rate_per_us"]),
                            atol=2.0e-10,
                        )
                    low.append([float(r["rate_per_us"]) for r in group])
                np.testing.assert_allclose(*low, atol=2.0e-10)
        record.extend({"run": sid, "ny": ny, "frame": tag, **r} for r in rows)
    response.output(out, {"thermal": record})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "source", "bin", "out"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    calculate(args.root, args.source, args.bin, args.out)
