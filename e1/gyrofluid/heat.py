"""Stencil dependence of signed ion heat flow at the first open midplane sample."""

import argparse
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from e0 import moment9
from e0.physics import EV
from scipy.stats import spearmanr

from forecast import e5_panel, exports
from freerun import fidelity, radial
from freerun import inputs as receipts

from . import inputs, scores

PAYLOAD = "d024bcabec5270982d8249222081d11cea67a201df3f20a5496eaf1684745cc4"
CELLS = (5, 11, 12, 13, 14)
STENCILS = {"edge": (5, 12), "center": (11, 13), "outer": (12, 13), "wide": (12, 14)}
VARIABLES = ("ne", "Ti", "exb_turb", "Qi")
SCALE = np.array([1e18, 1, 1e20, 1e3])
INDEX = (0, 2, 3, 5)
SEP = CELLS.index(12)


@dataclass(frozen=True)
class Window:
    ids: tuple
    power: np.ndarray
    delta: np.ndarray
    values: np.ndarray  # run, x, observable
    flags: np.ndarray  # run, x, observable, short/drift

    def __post_init__(self):
        n = len(self.ids)
        shape = (n, len(CELLS), len(VARIABLES))
        if (
            len(set(self.ids)) != n
            or self.values.shape != shape
            or self.flags.shape != (*shape, 2)
            or self.power.shape != (n,)
            or self.delta.shape != (n,)
            or np.isinf(self.values).any()
            or np.any((np.isnan(self.values).sum(2) % len(VARIABLES)) != 0)
        ):
            raise ValueError("Invalid aligned window")

    @property
    def heat(self):
        return self.values[:, SEP, 3]

    def gradient(self, stencil):
        i, j = (CELLS.index(x) for x in STENCILS[stencil])
        return (self.values[:, i, :2] - self.values[:, j, :2]).T

    def estimate(self, stencil, offset):
        dn, dt = self.gradient(stencil)
        n, t, gamma, _ = self.values[:, SEP].T
        ratio = np.divide(dt, dn, out=np.full_like(dt, np.nan), where=dn != 0)
        # Γ in 10^20 m^-2 s^-1, T in eV, output kW/m². Keep reversed Γ and Δn.
        return EV * 1e17 * gamma * (n * ratio - offset * t)

    def align(self, other):
        if self.ids != other.ids:
            raise ValueError("Unpaired runs")
        np.testing.assert_array_equal(self.power, other.power)
        np.testing.assert_array_equal(self.delta, other.delta)


def payload(root):
    path = root / "shaping/colors/final/index.html"
    inputs.guard(path)
    text = path.read_text().split("const data=", 1)[1]
    data, end = json.JSONDecoder().raw_decode(text)
    if hashlib.sha256(text[:end].encode()).hexdigest() != PAYLOAD:
        raise ValueError("Wrong scientific payload")
    return data


def atlas(root):
    data = payload(root)
    archive, dense = data["cases"], data["dense"]["cases"]
    cases = e5_panel.training()
    if (
        [(c.sid, c.kappa, c.delta, c.power) for c in cases]
        != [(c["run"], c["k"], c["d"], c["p"]) for c in archive]
        or len(dense) != 1020
        or any(c["valid"] != 1000 for c in archive + dense)
    ):
        raise ValueError("Wrong roster")
    for c in archive:
        np.testing.assert_allclose(c["G"]["12"][:2], c["M"]["12"][:2], rtol=0, atol=0.05)
    for group, rows, keys in [("train", archive, "ABGM"), ("dense", dense, "AB")]:
        for name in keys:
            values = np.full((len(rows), len(CELLS), 4), np.nan)
            flags = np.zeros((*values.shape, 2), dtype=bool)
            for i, row in enumerate(rows):
                for j, cell in enumerate(CELLS):
                    for l, col in enumerate(INDEX):
                        rec = row[name][str(cell)][2][col]
                        if rec is not None:
                            values[i, j, l], flags[i, j, l] = rec[0], rec[2:]
            yield (
                group + name,
                Window(
                    tuple(r["run"] for r in rows),
                    np.array([r["p"] for r in rows]),
                    np.array([r["d"] for r in rows]),
                    values,
                    flags,
                ),
            )


def extract(fields, geo):
    plane = radial.midplane(fields, geo, CELLS)
    good = ~moment9.nonpositive(plane.fields).sum(axis=(0, 3))[:2].any(axis=0)
    values = np.full((len(CELLS), 4), np.nan)
    flags = np.zeros((*values.shape, 2), dtype=bool)
    if good.any():
        estim, _, qc, _ = radial.window(
            radial.Plane(
                plane.fields[:, :, good], plane.exb[:, good], plane.grad_b[good], plane.weight[good]
            )
        )
        values[good] = np.stack([estim[k] for k in VARIABLES], axis=1) / SCALE
        flags[good] = np.stack([qc[k] for k in VARIABLES], axis=1)
    return values, flags


def validation(root):
    files, cfg = inputs.identity(root)
    cases = exports.cohort("validation")
    folder, tails = root / "h1/receipts", root / "fig11"
    inputs.guard(folder, tails)
    proofs = fidelity.tails(tails, cases)
    records = {"validA": [], "validB": [], "warm": []}
    for case, marker in zip(cases, cfg["settings"]["validation_markers"], strict=True):
        inputs.guard(folder / case.prefix, tails / case.sid)
        if receipts.inspect(folder, case)[0] != marker:
            raise ValueError("Wrong validation export")
        item = fidelity.window(folder, tails, case, marker, proofs[case.sid])
        inputs.check_run(item, marker)
        g = inputs.geometry(folder / case.prefix)
        records["validA"].append(extract(item.fields[:100], g))
        records["validB"].append(extract(item.fields[100:], g))
        records["warm"].append(extract(inputs.warm(root, case, item, files, cfg), g))
    for name, rows in records.items():
        values, flags = map(np.stack, zip(*rows, strict=True))
        yield (
            name,
            Window(
                tuple(c.sid for c in cases),
                np.array([c.power for c in cases]),
                np.array([c.delta for c in cases]),
                values,
                flags,
            ),
        )


def rho(a, b):
    if len(a) < 3 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return ""
    return float(spearmanr(a, b).statistic)


def errors(q, prediction):
    paired = np.isfinite(q) & np.isfinite(prediction)
    a, b = q[paired], prediction[paired]
    if not len(a):
        raise ValueError("No support")
    e = abs(a - b)
    return {
        "total": len(q),
        "paired": len(a),
        "inward": int((a < 0).sum()),
        "predicted_in": int((b < 0).sum()),
        "sign_hits": int((a * b > 0).sum()),
        "mae": e.mean(),
        "median_abs": np.median(e),
        "max_abs": e.max(),
        "rho": rho(a, b),
        "paired_zero_mae": abs(a).mean(),
    }


def rules(src, train):
    yield "zero", np.zeros(len(src.ids))
    yield "median", np.full(len(src.ids), np.median(train.heat))
    by_power = {p: np.median(train.heat[train.power == p]) for p in np.unique(train.power)}
    yield "power", np.array([by_power[p] for p in src.power])
    for name in STENCILS:
        yield name + "0", src.estimate(name, 0)
        yield name + "1", src.estimate(name, 1 / 40)


def groups(src):
    yield "all", np.ones(len(src.ids), dtype=bool)
    for power in np.unique(src.power):
        yield f"{power:g} MW", src.power == power
    for label, selection in (
        ("NT", src.delta < 0),
        ("PT", src.delta > 0),
        ("zero", src.delta == 0),
    ):
        if selection.any():
            yield label, selection


def signs(src, target, key, selection):
    dn, dt = src.gradient(key)
    support = selection & np.isfinite(dt) & np.isfinite(target.heat)
    drop, q = dt[support], target.heat[support]
    left, right = (CELLS.index(i) for i in STENCILS[key])
    qc = target.flags[:, SEP, 3] | src.flags[:, left, 1] | src.flags[:, right, 1]
    return {
        "total": int(selection.sum()),
        "paired": len(q),
        "inward": int((q < 0).sum()),
        "rises": int((drop < 0).sum()),
        "both": int(((q < 0) & (drop < 0)).sum()),
        "downhill": int((q * drop > 0).sum()),
        "rho": rho(q, drop),
        "median_drop_eV": np.median(drop),
        "median_Qi": np.median(q),
        "nonfalling_density": int((dn[support] <= 0).sum()),
        "short": int(qc[support, 0].sum()),
        "drift": int(qc[support, 1].sum()),
    }


def summarize(windows, dest):
    dest.mkdir(parents=True, exist_ok=True)
    train = windows["trainG"]
    checks, estimates, cases = [], [], []
    pairs = [(k, k) for k in windows] + [(s + "A", s + "B") for s in ("train", "dense", "valid")]
    for source, target in pairs:
        x, y = windows[source], windows[target]
        x.align(y)
        forecasts = dict(rules(x, train))
        if source != target:
            forecasts["persistence"] = x.heat
        for label, keep in groups(x):
            common = {"inputs": source, "target": target, "group": label}
            for k in STENCILS:
                checks.append({**common, "stencil": k, **signs(x, y, k, keep)})
            for k, pred in forecasts.items():
                estimates.append({**common, "rule": k, **errors(y.heat[keep], pred[keep])})
        if source in ("validB", "validA", "warm"):
            for i, sid in enumerate(x.ids):
                cases.append(
                    {
                        "inputs": source,
                        "target": target,
                        "run": sid,
                        "Qi": y.heat[i],
                        **{
                            k: pred[i] if np.isfinite(pred[i]) else ""
                            for k, pred in forecasts.items()
                            if k != "persistence"
                        },
                        "previous": x.heat[i] if source != target else "",
                    }
                )
    a, b = windows["trainG"], windows["trainM"]
    a.align(b)
    contrasts = []
    for k in STENCILS:
        diff = b.heat - a.heat
        gap = b.gradient(k)[1] - a.gradient(k)[1]
        for name, pred in (
            ("drop", gap),
            ("Q0", b.estimate(k, 0) - a.estimate(k, 0)),
            ("Q1", b.estimate(k, 1 / 40) - a.estimate(k, 1 / 40)),
        ):
            for label, keep in groups(a):
                row = errors(diff[keep], pred[keep])
                if name == "drop":
                    for field in ("mae", "median_abs", "max_abs"):
                        row[field] = ""
                contrasts.append({"stencil": k, "change": name, "group": label, **row})
    for name, records in [
        ("gradients", checks),
        ("heat", estimates),
        ("heat-validation", cases),
        ("heat-errors", contrasts),
    ]:
        scores.save(dest / (name + ".csv"), records)


def load(root):
    return {**dict(atlas(root)), **dict(validation(root))}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    inputs.guard(args.root, args.dest)
    summarize(load(args.root), args.dest)
