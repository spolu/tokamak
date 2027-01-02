"""Post hoc: separate the two signed faces of the same parallel DG cell at entry."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from gyrofluid import inputs, start
from gyrofluid.mixing import visible
from gyrofluid.nativeflux import account, archive, directions, reduce, stages
from gyrofluid.spatial.score import ratio, require

EVEN = [0, 1, 2, 4]
ODD = [3, 5, 6, 7]
END = [0, 15]
R = np.sqrt(3.0)
B = stages.BASIS


def faces(q, j):
    """Split the physical sum of the two surface terms. Include signs in both lifts."""
    require(
        q.shape == j.shape and q.shape[:2] == (2, 16) and q.shape[-1] == 8 and j.min() > 0,
        "bad parallel surface",
    )
    raw = ((q @ B) * j) @ B.T / 8
    lo = (raw[..., EVEN] - raw[..., ODD] / R) / 2
    hi = (raw[..., EVEN] + raw[..., ODD] / R) / 2
    delta = lo[:, 1:] + hi[:, :-1]
    scale = np.linalg.norm(raw)
    closure = ratio(np.linalg.norm(delta), scale)

    def physical(trace, side):
        part = np.empty_like(raw)
        part[..., EVEN] = trace
        part[..., ODD] = side * R * trace
        return ((part @ B) / j) @ B.T / 8

    left = physical(lo, -1)
    right = physical(hi, 1)
    require(np.linalg.norm(left + right - q) <= 1e-12 * np.linalg.norm(q), "parallel split")
    lower = np.zeros_like(left)
    upper = np.zeros_like(right)
    lower[:, 0] = left[:, 0]
    upper[:, -1] = right[:, -1]
    return {
        "lower_end": lower,
        "upper_end": upper,
        "ends": lower + upper,
        "z_interior": q - lower - upper,
    }, closure


def kinetic(path, log):
    j = np.fromfile(path / "jac.f64", "<f8").reshape(2, 16, 24, 8)
    _, raw, _, _ = next(stages.read_origin(path, j, log))
    modes = stages.harmonic(raw, 2)
    q = directions.route(np.moveaxis(account.derivatives(modes), -2, 0) * 1e-6, False)
    pieces, gap = faces(raw[..., 7, :] * 1.0e-6, j)
    q.update({k: stages.harmonic(h, 2) for k, h in pieces.items()})
    return modes[..., 0, :], j.mean(2), q, gap


def fluid(root, sub):
    _, states, j, poly, _ = directions.read_fluid(root, sub)
    rates = poly[0] * start.CS * 1.0e-6
    q = directions.route(rates, True)
    pieces, gap = faces(q["z_face"], j)
    q.update(pieces)
    extra = {}
    for key, k in [("stream", 43), ("penalty", 45)]:
        v, _ = faces(rates[k], j)
        extra[key] = v["ends"]
    extra["rest"] = q["ends"] - extra["stream"] - extra["penalty"]
    return states[0][0, :2], j, q, gap, extra


def channel(key, u, j):
    if key == "density":
        return (u @ B) * np.sqrt(j)
    return account.joint(u)[0 if key == "A" else 1]


def rate(x, y):
    return 2 * np.vdot(x, y).real / np.vdot(x, x).real


def norm2(x):
    return np.vdot(x, x).real


def measure(root, folder, pin, dest):
    inputs.guard(root, folder, folder / "ledger", dest, Path(__file__).parent)
    _, logs = archive.verify(folder, pin)
    n, jn, g, gap = kinetic(folder / "ledger", logs["observed"])
    tables = defaultdict(list)
    for sub in directions.RECEIPTS:
        h, j, p, gap_p, extra = fluid(root / "gfpenalty", sub)
        require(max(gap, gap_p) < 1.0e-10, "interior flux imbalance")
        for key in ("density", "A", "B"):
            tag = {"sub": sub, "mode": key}

            # Complex derivative difference in a fixed metric, independent of the test wave.
            def native(u, mode=key):
                return channel(mode, u, jn)

            def common(u, mode=key, weight=j):
                return channel(mode, u, weight)

            delta = common(g["rhs"] - p["rhs"])
            ref = common(g["rhs"])
            value = delta[:, END] if key == "density" else delta[END]
            row = tag | {
                "seed_rel": np.linalg.norm(common(n - h)) / np.linalg.norm(common(n)),
                "rate_rel": np.linalg.norm(delta) / np.linalg.norm(ref),
                "end_cells_fraction": norm2(value) / norm2(delta),
                "g_interior_rel": gap,
                "p_interior_rel": gap_p,
            }
            if key == "density":
                row["outside_radial_lift"] = visible.check(j[..., None], (g["rhs"] - p["rhs"]) @ B)[
                    "residual_fraction"
                ]
            else:
                row["outside_radial_lift"] = None
            tables["entry"].append(row)
            for k in (
                *directions.GROUPS,
                *directions.AXIS,
                "rhs",
                "central",
                "jump",
                "lower_end",
                "upper_end",
                "ends",
                "z_interior",
            ):
                diff = g[k] - p[k]
                part = common(diff)
                growth_g = rate(native(n), native(g[k]))
                growth_p = rate(common(h), common(p[k]))
                tables["entry_rates"].append(
                    tag
                    | {
                        "term": k,
                        "g_us": growth_g,
                        "p_us": growth_p,
                        "gap_us": growth_g - growth_p,
                        "using_g_us": rate(native(n), native(diff)),
                        "using_p_us": rate(common(h), part),
                        "projection": np.vdot(delta, part).real / norm2(delta),
                        "gap_left": np.linalg.norm(delta - part) / np.linalg.norm(delta),
                    }
                )
            for k, term in extra.items():
                tables["end_faces"].append(
                    tag | {"p_term": k, "rate_us": rate(common(h), common(term))}
                )
    reduce.save(tables, dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "folder", "pin", "dest"):
        parser.add_argument(name, type=str if name == "pin" else Path)
    args = parser.parse_args()
    measure(args.root, args.folder, args.pin, args.dest)
