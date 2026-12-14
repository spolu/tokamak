"""Offline M-1 diagnostics. No label use in forecasts or contour selection."""

import argparse
import os

import contourpy
import m_linear as linear
import m_scores as scores
import numpy as np
import torch
from m_objective import FAMILIES
from matplotlib.path import Path as Polygon

from tokop.cli.budget import atomic_json
from tokop.data.full import load_data
from tokop.data.source import digest

p = scores.p
MOMENTS = "33e71a6c21e7398f8ef982aec3c8ac75a1bb33fbcb42a194cc0146ad7182c610"
ARMS = ("A", "B", "C", "D")
LABELS = (
    "temperature",
    "density",
    "flux_loop",
    "ccbv",
    "obr",
    "obv",
    "saddle",
    "coil",
    "solenoid",
    "plasma_current",
)


def last_retained(x, hide):
    """Fill along time, never from later frames. Missing initial values get normalized zero."""
    last = np.zeros_like(x[:, 0])
    estimate = np.empty_like(x)
    for t in range(x.shape[1]):
        valid = np.isfinite(x[:, t]) & ~hide[:, t]
        last = np.where(valid, x[:, t], last)
        estimate[:, t] = last
    return estimate


def spatial(x, hide, radii, last):
    """Native Thomson positions. Empty frame falls back to causal carry. Never use sensor order."""
    out = last.copy()
    withheld = np.isfinite(x) & hide
    for i, t, k in zip(*np.nonzero(withheld.any(2)), strict=True):
        row = x[i, t, :, k]
        keep = np.isfinite(row) & ~hide[i, t, :, 0]
        if keep.any():
            r = radii[i]
            target = withheld[i, t, :, k]
            out[i, t, target, k] = np.interp(r[target], r[keep], row[keep])
    return out


def measurement_data(inputs, panel, shot):
    for name, key in (("profiles", "profile_mask"), ("sensors", "sensor_mask")):
        x = getattr(inputs, name).numpy()
        hide = panel[key].numpy()
        ok = np.isfinite(x) & hide
        carried = last_retained(x, hide)
        refs = {"last": carried[ok]}
        if name == "profiles":
            refs["spatial"] = spatial(x, hide, inputs.radii.numpy(), carried)[ok]
            families = np.arange(2)
        else:
            families = np.repeat(np.arange(2, len(LABELS)), FAMILIES)
        groups = np.broadcast_to(families, ok.shape)[ok]
        ids = np.repeat(shot, ok.reshape(len(shot), -1).sum(1))
        yield name, x[ok], groups, ids, refs


def measurement_errors(pred, y, groups, ids):
    """RMSE per shot and family, averaging shots rather than squared residuals."""
    if pred.shape != y.shape or not np.isfinite(pred).all():
        raise ValueError("Invalid measurement support")
    out = {}
    for k in np.unique(groups):
        keep = groups == k
        _, which, n = np.unique(ids[keep], return_inverse=True, return_counts=True)
        squared = (pred[keep].astype(float) - y[keep]) ** 2
        out[LABELS[k]] = {
            "readings": int(keep.sum()),
            "shots": len(n),
            "rmse": float(np.sqrt(np.bincount(which, squared) / n).mean()),
        }
    return out


def loop(field, geometry, r, z):
    """Largest enclosed area among closed contours through predicted flux level around predicted axis."""
    axis = geometry[:2]
    span = geometry[2]
    if not np.isfinite(geometry).all() or abs(span) < 1e-6 or not np.isfinite(field).all():
        return None
    contours = contourpy.contour_generator(x=r, y=z, z=field, name="serial").lines(span)
    best = None
    area = 0.0
    for path in contours:
        if (
            len(path) < 4
            or not np.array_equal(path[0], path[-1])
            or not Polygon(path).contains_point(axis)
        ):
            continue
        x, y = path.T
        size = abs(x[:-1] @ y[1:] - y[:-1] @ x[1:])
        if size > area:
            area = size
            best = path[:-1]
    return best


def distance(a, b):
    """Symmetric mean of vertex-to-nearest-segment distances, in cm for metre coordinates."""

    def nearest(x, y):
        v = np.roll(y, -1, axis=0) - y
        d = x[:, None, :] - y
        v2 = np.einsum("ij,ij->i", v, v)
        t = (np.einsum("ijk,jk->ij", d, v) / v2.clip(min=1e-30)).clip(0, 1)
        u = d - t[..., None] * v
        return np.sqrt(np.einsum("ijk,ijk->ij", u, u).min(1)).mean()

    return 50 * (nearest(a, b) + nearest(b, a))


def relative_error(y, pred, spacing):
    def ratio(diff, base):
        axes = tuple(range(1, base.ndim))
        norm = (base**2).sum(axis=axes)
        if np.any(norm <= 0):
            raise ValueError("Zero field or gradient norm")
        return np.sqrt((diff**2).sum(axis=axes) / norm)

    def gradient(x):
        return np.stack(np.gradient(x, *spacing, axis=(1, 2)), axis=1)

    return ratio(pred - y, y), ratio(gradient(pred - y), gradient(y))


class Equilibria:
    def __init__(self, data, shot, stats):
        schema = p.BASE / "channels.json"
        if digest(schema) != p.b.read(p.PUBLIC / "M-0-training.json")["checks"]["schema_sha256"]:
            raise ValueError("Changed field grid")
        grid = p.b.read(schema)
        self.r, self.z = (np.asarray(grid[k]) for k in ("r", "z"))
        self.spacing = stats["spacing"]
        for v, h in zip((self.z, self.r), self.spacing, strict=True):
            np.testing.assert_allclose(np.diff(v), h, rtol=0, atol=1e-10)
        index = data.map_index[:, -1].numpy()
        self.valid = index > 0
        self.shot = shot[self.valid]
        self.index = index[self.valid]
        if len(self.index) != 9438:
            raise ValueError("Wrong label support")
        self.basis = stats["basis"].astype(float)
        self.geometry = data.geometry.numpy()[self.index]
        self.field = data.field.numpy()
        points = data.contour.numpy()[self.index].astype(float)
        self.boundary = np.stack(
            [v[0] + (points[..., i] + 1) * (v[-1] - v[0]) / 2 for i, v in enumerate((self.r, self.z))],
            axis=-1,
        )

    def evaluate(self, physical):
        n = len(self.index)
        if physical.shape != (n, 259) or not np.isfinite(physical).all():
            raise ValueError("Invalid equilibrium estimates")
        out = np.empty((n, 4))
        out[:, 2] = 100 * np.linalg.norm(physical[:, -3:-1] - self.geometry[:, :2], axis=-1)
        for start in range(0, n, 256):
            subset = slice(start, start + 256)
            field = (physical[subset, :256] @ self.basis).reshape(-1, 65, 65)
            y = self.field[self.index[subset]].astype(float)
            out[subset, 0], out[subset, 1] = relative_error(y, field, self.spacing)
            for i, f in enumerate(field, start):
                path = loop(f, physical[i, -3:], self.r, self.z)
                out[i, 3] = np.nan if path is None else distance(path, self.boundary[i])
        if not np.isfinite(out[:, :3]).all() or np.isinf(out[:, 3]).any():
            raise ValueError("Invalid equilibrium metrics")
        return out


def reduce_shots(ids, values):
    """Each column is a seed. Median over windows, mean over seeds, then median over shots."""
    if values.ndim != 2 or len(values) != len(ids) or not np.isfinite(values).all():
        raise ValueError("Incomplete paired support")
    if not len(ids):
        return {"origins": 0, "shots": 0, "median": None}
    ordered = np.argsort(ids)
    cut = np.flatnonzero(np.diff(ids[ordered])) + 1
    medians = np.stack([np.median(x, axis=0) for x in np.split(values[ordered], cut)])
    return {
        "origins": len(ids),
        "shots": len(medians),
        "median": float(np.median(medians.mean(1))),
        "by_seed": np.median(medians, axis=0).tolist(),
    }


def field_summary(ids, models):
    common = {k: np.isfinite(v[:, :, 3]).all(1) for k, v in models.items()}
    supports = {
        "all": np.logical_and.reduce(list(common.values())),
        "neural": np.logical_and.reduce([common[k] for k in ARMS]),
    }
    summary = {}
    for name, v in models.items():
        valid = np.isfinite(v[:, :, 3])
        out = summary[name] = {
            metric: reduce_shots(ids, v[:, :, k])
            for k, metric in enumerate(("field", "gradient", "axis_cm"))
        }
        out["closed_fraction"] = float(valid.mean())
        out["failed_by_seed"] = (~valid).sum(0).tolist()
        for cohort, mask in supports.items():
            if cohort == "all" or name in ARMS:
                out["boundary_cm_" + cohort] = reduce_shots(ids[mask], v[mask, :, 3])
    return summary


def verified_panel(entry, report):
    path, meta, _ = entry
    row = scores.fit.verified(path, meta)
    identity = scores.panel_check(path, report)
    panel = torch.load(path / "panel.pt", map_location="cpu", weights_only=True)
    return identity, panel, row["auxiliary_sha256"]


def run(seeds):
    torch.set_num_threads(4)
    mapping = scores.verify_plan(final=len(seeds) == 5)
    source = linear.TRAIN / "linear-moments.npz"
    if digest(source) != MOMENTS:
        raise ValueError("Changed reference moments")
    mean, weights = linear.load(source)
    audit, train, selection, w, cases = load_data()
    del train, selection, cases
    stats = p.b.training_stats()
    data = p.b.load(w, "report", audit["stats"], stats, "cpu")
    eq = Equilibria(data, w.shot_id, stats)
    baseline = linear.features(data.inputs.sensors.numpy()[eq.valid, -1]) @ weights
    fields = {
        "mean": [eq.evaluate(np.broadcast_to(mean, baseline.shape))],
        "ridge": [eq.evaluate(baseline)],
    }
    print("Verified training references", len(eq.shot), "labeled origins", flush=True)
    panels = {}
    hashes = {}
    for seed in seeds:
        estimates = {}
        matches = set()
        for arm in ARMS:
            key = f"{arm}-P-{seed}"
            identity, aux, hashes[key] = verified_panel(mapping[key], data)
            matches.add(identity)
            if len(matches) != 1:
                raise ValueError("Evictions differ by model")
            estimate = (
                aux["field_codes"].numpy()[eq.valid, -1].astype(float) * stats["std"] + stats["mean"]
            )
            fields.setdefault(arm, []).append(eq.evaluate(estimate))
            estimates[arm] = {k: aux[k].numpy() for k in ("profiles", "sensors")}
            print("Scored", key, flush=True)
        results = panels[str(seed)] = {}
        for name, y, groups, ids, refs in measurement_data(data.inputs, aux, w.shot_id):
            for method, pred in (refs | {k: v[name] for k, v in estimates.items()}).items():
                results.setdefault(method, {}).update(measurement_errors(pred, y, groups, ids))
        if any(set(results[k]) != set(LABELS) for k in (*ARMS, "last")) or set(
            results["spatial"]
        ) != set(LABELS[:2]):
            raise ValueError("Missing family support")
    models = {k: np.stack(v, axis=1) for k, v in fields.items()}
    return {
        "seeds": seeds,
        "plan_sha256": digest(scores.PLAN),
        "reference_sha256": MOMENTS,
        "auxiliary_sha256": hashes,
        "labeled_origins": len(eq.shot),
        "equilibrium": field_summary(eq.shot, models),
        "measurements": panels,
    }


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-seed", type=int, choices=range(17, 22))
    args = parser.parse_args()
    if args.check_seed:
        out = scores.ROOT / f"auxiliary-{args.check_seed}.json"
        seeds = [args.check_seed]
    else:
        seeds = list(range(17, 22))
        out = p.PUBLIC / "M-1-reconstruction.json"
    atomic_json(out, run(seeds))
    print("Verified", out)
