"""Verify and project the spatial DG electron density equation at the initial instant."""

import argparse
import csv
import hashlib
import io
import subprocess
from collections import defaultdict
from pathlib import Path

import numpy as np

from gyrofluid import inputs, response
from gyrofluid.spatial import cases, panel, run, score


def measured(a, k):
    return score.norm(score.mode(a[0, ..., 0], k))


def diagnose(root, source, binaries, out):
    inputs.guard(root, source, binaries, out, Path(__file__).parent)
    record = []
    budgets = []
    for key, (g, a, b, x, y, _) in panel.origins(root):
        sid, ny, tag, arm = key
        if not tag or run.reject(sid, arm):
            continue
        path = source / (run.stem(key) + ".bin")
        inputs.guard(path, out)
        ks = score.targets(sid, ny, tag)
        if run.digest(path) != hashlib.sha256(cases.packet(g, x)).hexdigest():
            raise ValueError("origin")
        raw = subprocess.check_output(
            [binaries / f"tendency{ny}", path, *map(str, ks)], text=True, timeout=30
        )
        rows = list(csv.DictReader(io.StringIO(raw)))
        for k in ks:
            selected = [r for r in rows if int(r["k"]) == k]
            label = {"run": sid, "ny": ny, "frame": tag, "arm": arm, "k": k}
            init = measured(x, k)
            target = measured(y, k)
            avg = np.log(target / init) / (1.0e6 * (b - a))
            terms = defaultdict(float)
            (total,) = [r for r in selected if r["component"] == "total"]
            for row in selected:
                np.testing.assert_allclose(float(row["initial"]), init, rtol=5.0e-9, atol=2.0e-15)
                record.append(label | row)
                if row["component"] == "total":
                    continue
                rate = float(row["rate_per_us"])
                terms[row["component"]] += rate
                terms[row["axis"]] += rate
                if row["component"] == "penalty":
                    terms[row["axis"] + "_penalty"] += rate
            full = float(total["rate_per_us"])
            np.testing.assert_allclose(full, terms["x"] + terms["y"] + terms["z"], atol=2.0e-8)
            budgets.append(
                label
                | {
                    "dg_initial": full,
                    "native_interval": avg,
                    **{
                        f: terms[f]
                        for f in (
                            "x",
                            "y",
                            "z",
                            "zonal_flow",
                            "perturbed_flow",
                            "product",
                            "streaming",
                            "magnetic",
                            "penalty",
                            "inner",
                            "outer",
                            "sheath",
                            "x_penalty",
                            "y_penalty",
                            "z_penalty",
                        )
                    },
                }
            )
    response.output(out, {"components": record, "tendency": budgets})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "source", "bin", "out"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    diagnose(args.root, args.source, args.bin, args.out)
