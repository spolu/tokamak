"""Native admission: where positivity fails, and what the charge-preserving contrast changes."""

import argparse
from pathlib import Path

import numpy as np

from gyrofluid import inputs, response
from gyrofluid.spatial import cases, panel, run


def locations(a):
    for name, b in (("means", None), ("nodes", 0), ("x", 1), ("y", 2), ("z", 4), ("corners", 7)):
        samples = a[:8, ..., :1] if b is None else a[:8] @ cases._basis(b)
        n, m, r, h = np.split(samples, 4)
        bad = (n <= 0) | (n * r <= m * m) | (h <= 0)
        x = np.where(bad)[1]
        z = np.where(bad)[3]
        yield {
            "site": name,
            "failures": int(bad.any(axis=0).sum()),
            "species_points": int(bad.sum()),
            "inner_pair": int((x < 2).sum()),
            "limiter_pair": int(((x >= 11) & (x <= 12)).sum()),
            "ends": int(((z == 0) | (z == 15)).sum()),
            "elc_n": int((n[0] <= 0).sum()),
            "ion_n": int((n[1] <= 0).sum()),
            "elc_Tpar": int(((n[0] > 0) & (n[0] * r[0] <= m[0] ** 2)).sum()),
            "ion_Tpar": int(((n[1] > 0) & (n[1] * r[1] <= m[1] ** 2)).sum()),
            "elc_Tperp": int(((n[0] > 0) & (h[0] <= 0)).sum()),
            "ion_Tperp": int(((n[1] > 0) & (h[1] <= 0)).sum()),
            "min_n": float(n.min()),
            "min_Tpar": float(np.min((r[n > 0] / n[n > 0]) - (m[n > 0] / n[n > 0]) ** 2)),
        }


def effects(a, y):
    # All coefficients are normalized by sqrt(8): the Euclidean norm implements the physical volume RMS at uniform J.
    q = a[1] - a[0]
    q2 = y[1] - y[0]
    yield {
        "field": "charge",
        "max_difference": float(abs(q - q2).max()),
        "maximum_nonconstant_k_error": float(
            abs(np.fft.rfft(q - q2, axis=1, norm="forward")[:, 1:]).max()
        ),
        "rms_change": float(np.linalg.norm(q - q2) / np.linalg.norm(q)),
        "slope_rms_change": float(
            np.linalg.norm(q[..., 1:] - q2[..., 1:]) / np.linalg.norm(q[..., 1:])
        ),
    }
    for i, k in enumerate(("ne", "ni", "M1e", "M1i", "M2pare", "M2pari", "M2perpe", "M2perpi")):
        d = a[i] - y[i]
        yield {
            "field": k,
            "max_difference": float(abs(d).max()),
            "maximum_nonconstant_k_error": float(
                abs(np.fft.rfft(d, axis=1, norm="forward")[:, 1:]).max()
            ),
            "rms_change": float(np.linalg.norm(d) / np.linalg.norm(a[i])),
            "slope_rms_change": float(np.linalg.norm(d[..., 1:]) / np.linalg.norm(a[i, ..., 1:])),
        }


def run_diagnostic(root, out):
    inputs.guard(root, out, Path(__file__).parent)
    where = []
    change = []
    for sid, ny in run.GRIDS:
        inputs.guard(root, out)
        _, frames = cases.load(root, sid, ny)
        for tag, (clock, dg) in frames.items():
            label = {"run": sid, "ny": ny, "frame": tag, "us": clock * 1.0e6}
            for r in locations(dg):
                where.append(label | r)
            if tag in run.frames(sid, ny) and tag:
                alt = panel.contrast(dg)
                if any(cases.check(alt).values()):
                    raise ValueError("unexpected contrast violation")
                change.extend(label | r for r in effects(dg, alt))
    response.output(out, {"location": where, "background": change})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    run_diagnostic(args.root, args.out)
