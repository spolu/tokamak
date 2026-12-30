"""Compare spectral shape, not amplitude or growth rate, across two execution paths."""

import argparse
import json
import re
from pathlib import Path

import numpy as np

from forecast import data, exports

from .. import inputs, onset, response, start
from . import measure, variant
from .panel import require


def dipole(ny):
    """Fractions of nonuniform power for a signed pair in adjacent cells."""
    require(ny >= 4 and ny % 2 == 0, "even y grid required")
    k = np.arange(1, ny // 2 + 1)
    return 2 * np.where(2 * k == ny, 1, 2) * np.sin(np.pi * k / ny) ** 2 / ny


def projection(power, err=0.0):
    """Bound each share by the norm of the entire cell-mean rounding uncertainty."""
    rms = np.sqrt(power.sum())
    require(0 <= err < rms and np.all(power >= 0), "unresolved spectrum")
    lo = (np.maximum(np.sqrt(power) - err, 0) / (rms + err)) ** 2
    hi = np.minimum(1, ((np.sqrt(power) + err) / (rms - err)) ** 2)
    return power / power.sum(), lo, hi


def observed(a):
    p = onset.power(a[None])[0].mean(axis=(0, 2))
    return p


def archive(root, sid):
    (case,) = [c for c in exports.cohort("pilot") if c.sid == sid]
    base = root / "inputs"
    marker = root / "h1/receipts" / case.prefix / exports.MARKER
    path = base / case.prefix
    inputs.guard(marker, path / "core", path / "extended")
    require(exports.verify(base, case) == exports.digest(marker), "changed marker")
    c, x = [json.loads((path / part / "index.json").read_bytes()) for part in ("core", "extended")]
    ix, t, rev = data.clock(c, x)
    require(
        np.array_equal(ix[:9], np.arange(9)) and set(rev[:9]) == {variant.REV[:12]},
        "missing or changed origin",
    )
    cols, _ = data.columns(c, x)
    fields = np.load(path / "extended/fields.npy", mmap_mode="r", allow_pickle=False)
    require(fields.dtype == np.float32, "not a float32 export")
    for j in range(1, 9):
        a = fields[j, cols[:2]]
        f = a.astype(float) / start.N0
        if np.sqrt(observed(f[0]).sum()) > 1.0e-4:
            # At a binary exponent boundary use the larger adjacent spacing.
            err = np.spacing(np.abs(a)).astype(float) * 0.5 / start.N0
            return t[j], f, np.sqrt(np.mean(err**2, axis=(1, 2, 3)))
    raise ValueError("archive never crossed threshold")


def run(root, job, out):
    inputs.guard(root, job, out)
    _, proof, folder = response.checked(job, (measure.CPU,))
    require(proof["exit"] == 0, "incomplete first-step panel")
    rows = []
    theory = dipole(24)
    for sid in start.PILOT:
        d = folder / (sid + "-base")
        (dt,) = re.findall(r"^COLD_END 1 (\S+) 1$", (d / "pilot.log").read_text(), re.MULTILINE)
        first = measure.diagnostics(d, 10001, float(dt), 24)[:2, ..., 0]
        for label, (t, f, err) in (
            ("cpu", (float(dt), first, [0.0, 0.0])),
            ("archive", archive(root, sid)),
        ):
            for i, tag in enumerate(("ne", "ni")):
                p = observed(f[i])
                frac, lo, hi = projection(p, err[i])
                for j, v in enumerate(frac):
                    rows.append(
                        {
                            "run": sid,
                            "source": label,
                            "field": tag,
                            "us": t * 1e6,
                            "k": j + 1,
                            "dipole": theory[j],
                            "share": v,
                            "fp32_lower": lo[j] if label == "archive" else None,
                            "fp32_upper": hi[j] if label == "archive" else None,
                        }
                    )
    response.output(out, {"bias": rows})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "job", "out"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    run(args.root, args.job, args.out)
