"""Post hoc physical screen on the native startup packets. Does not change the onset gate."""

import argparse
import json
from pathlib import Path

import numpy as np
from e0.moment9 import nonpositive

from gyrofluid import inputs, response, start
from gyrofluid.kinetic import panel, readout
from gyrofluid.kinetic.panel import require

FLAGS = ("bad_ne", "bad_ni", "bad_Tpar_e", "bad_Tpar_i", "bad_Tperp_e", "bad_Tperp_i")


def measure(a):
    """Normalized DG cell means. E0 counts undefined T at n <= 0 as density failure only."""
    require(
        a.shape in ((9, 36, 24, 16), (9, 36, 48, 16))
        and a.dtype == np.float64
        and np.isfinite(a).all(),
        "invalid diagnostic field",
    )
    flags = nonpositive(a[None])[0]
    return {
        "cells": a[0].size,
        "bad_cells": int(np.count_nonzero(flags.any(axis=0))),
        **{name: int(x.sum()) for name, x in zip(FLAGS, flags, strict=True)},
        "min_ne_m3": float(a[0].min() * start.N0),
        "min_ni_m3": float(a[1].min() * start.N0),
        "max_abs_phi_V": float(np.max(np.abs(a[8])) * start.T0),
    }


def collect(folder, report_sha256):
    """Run after the primary readout. Recheck all packet hashes and headers, even for partials."""
    inputs.guard(folder, Path(__file__).parent)
    report = json.loads(readout.read_checked(folder / "report.json", report_sha256, 2**20))
    runtime = json.loads(readout.read_checked(folder / "runtime.json", report["runtime"], 2**20))
    require(runtime["sha256"] == panel.PINS, "wrong executable")
    require(set(report["lanes"]) == {panel.lane(*key) for key in panel.PANEL}, "wrong lanes")
    result = []
    for sid, arm in panel.PANEL:
        name = panel.lane(sid, arm)
        ny = 48 if arm == "y48" else 24
        samples = report["lanes"][name]["samples"]
        require(
            tuple(r["tag"] for r in samples) == panel.TAGS[: len(samples)], "not a packet prefix"
        )
        for r in samples:
            tag, t = r["tag"], r["time_s"]
            raw = readout.read_checked(folder / name / f"{tag:05}.tar", r["sha256"], 18 * 2**20)
            a = readout.decode_packet(raw, tag, t, ny)[..., 0]
            result.append(
                {"run": sid, "arm": arm, "ny": ny, "tag": tag, "us": t * 1e6, **measure(a)}
            )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("report_sha256")
    p.add_argument("out", type=Path)
    args = p.parse_args()
    response.output(args.out, {"validity": collect(args.folder, args.report_sha256)})
