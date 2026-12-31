"""Charge-preserving two-cell density reconstruction, diagnostics only."""

import argparse
from pathlib import Path

import numpy as np

from gyrofluid import inputs, response
from gyrofluid.spatial import cases, drive, panel, radial, run, score


def edge(means):
    """Match the x2 mean at the x1 outer face and share the x0/x1 trace."""
    inc = np.zeros_like(means)
    inc[1] = means[2] - means[1]
    inc[0] = means[1] - means[0] - inc[1]
    return inc / np.sqrt(3.0)


def snapshots(sid, ny):
    for frame in run.frames(sid, ny)[1:]:
        for k in score.targets(sid, ny, frame):
            yield "original", frame, k
    for frame in (3, 5) if sid == "00194" else (4, 7):
        yield "other", frame, 11 if sid == "00194" else 7
        if ny == 48:
            yield "other", frame, 22


def calculate(root, binaries, out):
    inputs.guard(root, out, binaries, Path(__file__).parent)
    record = []
    for sid, ny in run.GRIDS:
        g, frames = cases.load(root, sid, ny)
        for group, tag, k in snapshots(sid, ny):
            inputs.guard(root, out)
            _, a = frames[tag]
            alt = panel.contrast(a)
            ne = a[0, ..., 0]
            before = a[0].mean(axis=1)
            after = alt[0].mean(axis=1)
            common = a[:2].mean(axis=(0, 2))
            B = cases._basis()
            computed = drive.potential(g, a, binaries / f"check_poisson{ny}")
            velocity = drive.electric(g, computed)
            approx = radial.estimate(common[..., 0])
            designs = {"native": before @ B, "contrast": after @ B}
            for label, est in {
                "measured_x": common[..., 1],
                **approx,
                "two_cell": edge(common[..., 0]),
            }.items():
                designs[label] = designs["contrast"] + est[..., None] * B[1]
            parts = {
                name: drive.rates(g, velocity, u, ne, k)["total"] for name, u in designs.items()
            }
            key = {
                "run": sid,
                "ny": ny,
                "frame": tag,
                "k": k,
                "sample": group,
                "amplitude": score.norm(score.mode(ne, k)),
            }
            delta = parts["native"] - parts["contrast"]
            for name in ("central", "quadratic", "minmod", "two_cell", "measured_x"):
                val = parts[name]
                record.append(
                    key
                    | {
                        "design": name,
                        "full": parts["native"],
                        "contrast": parts["contrast"],
                        "lost": delta,
                        "estimate": val,
                        "recovery": score.ratio(val - parts["contrast"], delta),
                        "error": score.ratio(abs(val - parts["native"]), abs(delta)),
                    }
                )
    response.output(out, {"edge": record})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "bin", "out"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    calculate(args.root, args.bin, args.out)
