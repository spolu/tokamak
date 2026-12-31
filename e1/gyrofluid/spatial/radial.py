"""No-fit, cell-mean estimates for the missing common radial electron density slope.

Only a simultaneous charge-field diagnostic. No time evolution or potential labels
enter the reconstruction.
"""

import argparse
from pathlib import Path

import numpy as np

from gyrofluid import inputs, response
from gyrofluid.spatial import cases, drive, panel, run, score


def estimate(ring):
    d = np.diff(ring, axis=0)
    # Slope in cell widths to normalized spatial coefficient.
    k = 1 / (2 * np.sqrt(3))
    central = np.gradient(ring, axis=0, edge_order=1) * k
    edge2 = np.gradient(ring, axis=0, edge_order=2) * k
    a, b = d[:-1], d[1:]
    limited = np.zeros_like(ring)
    limited[1:-1] = np.where(a * b > 0, np.sign(a) * np.minimum(abs(a), abs(b)), 0) * k
    return {"central": central, "quadratic": edge2, "minmod": limited}


def calculate(root, binaries, out):
    inputs.guard(root, out, binaries, Path(__file__).parent)
    record = []
    sites = []
    for sid, ny in run.GRIDS:
        g, frames = cases.load(root, sid, ny)
        for tag in run.frames(sid, ny)[1:]:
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
            approximations = estimate(common[..., 0])
            designs = {"native": before @ B, "contrast": after @ B}
            for label, est in {"measured_x": common[..., 1], **approximations}.items():
                designs[label] = designs["contrast"] + est[..., None] * B[1]
            for k in score.targets(sid, ny, tag):
                key = {"run": sid, "ny": ny, "frame": tag, "k": k}
                parts = {name: drive.rates(g, velocity, u, ne, k) for name, u in designs.items()}
                diff = parts["native"]["total"] - parts["contrast"]["total"]
                for label, row in parts.items():
                    record.append(
                        key
                        | {
                            "design": label,
                            "fraction": score.ratio(
                                row["total"] - parts["contrast"]["total"], diff
                            ),
                            **row,
                        }
                    )
                # Linearity of the diagnostic in the binormally uniform density.
                for cell in (0, 1, 2):
                    for label, slope in {"measured_x": common[..., 1], **approximations}.items():
                        local = np.zeros_like(slope)
                        local[cell] = slope[cell]
                        rate = drive.rates(g, velocity, local[..., None] * B[1], ne, k)
                        sites.append(
                            key
                            | {
                                "cell": cell,
                                "design": label,
                                "mean_slope": slope[cell].mean(),
                                "rms_slope": np.sqrt((slope[cell] ** 2).mean()),
                                "contribution": rate["total"],
                                "fraction": score.ratio(rate["total"], diff),
                            }
                        )
    response.output(out, {"radial": record, "sites": sites})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "bin", "out"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    calculate(args.root, args.bin, args.out)
