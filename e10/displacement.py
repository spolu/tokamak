"""Post-hoc E10 checks. Separate stale profiles from stale turbulence, no inference."""

import argparse
import json
from pathlib import Path

import numpy as np
from freerun import inputs, radial, setup

from e0 import floor, moment9

from .check_law import C, stats
from .transport import UNIT, cases


def measure(fields, geo):
    p = radial.midplane(fields, geo, [11, 12, 13])
    d = moment9.diagnostics(p.fields, p.exb, p.grad_b)
    n, v = d["ni"], p.exb
    gap = d["Tperpi"] - d["Tpari"]

    def avg(a):
        return floor.average(a, p.weight)

    def center(a):
        return a - avg(a)[None, :, None]

    def derivative(a):
        return (a[2] - a[0]) / (avg(n)[2] - avg(n)[0])

    # P = −e/3 cov(D, Γi). Expand Γi = n v + n Tperp gradB at this same site.
    def contribution(flux):
        return -UNIT / 3 * avg(center(gap) * center(flux))[1]

    g = UNIT * avg(center(n) * center(v))[1]
    mean_n = avg(n)[1]
    row = {
        "P": contribution(d["Gammai"]),
        "Q": 1.5 * UNIT * avg(center(d["Ti"]) * center(d["Gammai"]))[1],
        "linear": contribution(mean_n * v),
        "mean_v": contribution(avg(v)[1] * n),
        "triple": contribution(center(n) * center(v)),
        "grad_b": contribution(n * d["Tperpi"] * p.grad_b),
        "density_slope": -mean_n / 3 * (avg(center(n) * center(gap)) / avg(center(n) ** 2))[1],
        "gradient": -mean_n / 3 * derivative(avg(gap)),
        "temperature": 1.5 * mean_n * derivative(avg(d["Ti"])),
        "gap": avg(gap)[1],
        "flux": g,
    }
    if not np.isfinite(list(row.values())).all():
        raise ValueError("Invalid comparison")
    np.testing.assert_allclose(
        row["P"], sum(row[k] for k in ("linear", "mean_v", "triple", "grad_b")), atol=1e-10
    )
    return row


def observations(root, panel, group):
    rows = []
    for run, geo in cases(root, panel, group):
        f = run.fields[-200:]
        # Index 0 is the preceding 200 µs (A). Indices 1–10 partition B into 20 µs blocks.
        rows.append(
            [measure(f[:100], geo), *(measure(f[t : t + 10], geo) for t in range(100, 200, 10))]
        )
    return {k: np.array([[r[k] for r in run] for run in rows]) for k in rows[0][0]}


def compare(x, constant):
    a = {k: row[:, :1] for k, row in x.items()}
    b = {k: row[:, 1:] for k, row in x.items()}
    result = {}
    for key, coefficient in [("wave", C * x["gap"]), ("gradient", x["gradient"])]:
        old, now = coefficient[:, :1], coefficient[:, 1:]
        for name, estimate in [
            ("current", now * b["flux"]),
            ("old_profile", old * b["flux"]),
            ("old_flux", now * a["flux"]),
            ("both_old", np.broadcast_to(old * a["flux"], now.shape)),
        ]:
            result[key + "_" + name] = stats(b["P"], estimate)
    result["A_mean"] = stats(b["P"], np.broadcast_to(a["P"], b["P"].shape))
    result["flux_only"] = stats(b["P"], constant * b["flux"])
    result["density_slope"] = stats(b["P"], b["density_slope"] * b["flux"])
    result["Q_gradient"] = stats(b["Q"], b["temperature"] * b["flux"])
    result["Q_zero"] = stats(b["Q"], np.zeros_like(b["Q"]))
    result["P_zero"] = stats(b["P"], np.zeros_like(b["P"]))
    result["P_linear_only"] = stats(b["P"], b["linear"])
    for key in ("P", "linear", "mean_v", "triple", "grad_b"):
        result[key] = {"mean": b[key].mean().item(), "mean_abs": abs(b[key]).mean().item()}
    ratio = b["gradient"] / b["gap"]
    result["gradient_over_gap"] = np.quantile(ratio, [0.1, 0.5, 0.9]).tolist()
    return result


def main(root, out):
    setup.frozen()
    panel = inputs.prepare(root / "h1/receipts")
    train = observations(root, panel, "pilot")
    g, p = train["flux"][:, 1:], train["P"][:, 1:]
    constant = np.median((g * p).sum(1) / (g**2).sum(1)).item()
    check = observations(root, panel, "validation")
    result = {"constant_eV": constant, "validation_B": compare(check, constant)}
    with out.open("x") as f:
        json.dump(result, f, allow_nan=False, sort_keys=True, indent=2)
        f.write("\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("out", type=Path)
    main(**vars(cli.parse_args()))
