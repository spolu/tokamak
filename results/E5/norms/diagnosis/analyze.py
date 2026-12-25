"""Retrospective E5 analysis of verified saved trajectories. No inference or optimization."""

import argparse
import json
from pathlib import Path

import numpy as np
from forecast import data, exports, stats
from freerun import startup_metrics as sm

from results.E5 import endpoints

MODELS = ("xxl-1.6m", "rmse", "mae", "relative")
OBJECTIVES = ("mse", "rmse", "mae", "relative", "weighted")
WIDTH = 100


def require(ok, message):
    if not ok:
        raise ValueError(message)


def gradients(error, target):
    """One example, derivative in standardized output space. Omit common 1/(9N)."""
    e, y = (np.asarray(x, dtype=np.float64) for x in (error, target))
    require(e.shape == y.shape and e.ndim == 4 and len(e) == 9, "Expected nine fields")
    require(np.isfinite(e).all() and np.isfinite(y).all(), "Nonfinite inputs")
    r2 = np.mean(e**2, axis=(1, 2, 3), keepdims=True)
    s = np.sqrt(np.mean(y**2, axis=(1, 2, 3), keepdims=True)) + 1e-6 / np.sqrt(y[0].size)
    r = np.sqrt(r2)
    yield "mse", 2 * e
    yield "rmse", e / np.sqrt(r2 + 1e-12)
    yield "mae", np.sign(e)
    yield "relative", np.divide(e, r * s, out=np.zeros_like(e), where=r > 0)
    yield "weighted", 2 * e / s


def shares(prediction, target, density):
    require(prediction.shape == target.shape == (9, *data.GRID), "Warm frame")
    require(density.shape == data.GRID and np.isfinite(density).all(), "Density")
    fluct = np.abs(density - density.mean(axis=1, keepdims=True))
    low = density <= np.quantile(density, 0.1)
    high = fluct >= np.quantile(fluct, 0.9)
    for name, g in gradients(prediction.astype(float) - target, target):
        energy = g**2
        require(0 < energy.sum() < np.inf, "Undefined gradient shares")
        energy /= energy.sum()
        by_field = energy.sum(axis=(1, 2, 3))
        spatial = energy.sum(axis=0)
        yield {
            "objective": name,
            **dict(zip(data.FIELDS, by_field, strict=True)),
            "x0_9": spatial[:10].sum(),
            "x10_13": spatial[10:14].sum(),
            "x14_29": spatial[14:30].sum(),
            "x30_35": spatial[30:].sum(),
            "x35": spatial[-1].sum(),
            "low_ne": spatial[low].sum(),
            "high_abs_dn": spatial[high].sum(),
            "low_fraction": low.mean(),
            "high_fraction": high.mean(),
        }


def trailing(x):
    x = np.asarray(x, dtype=np.float64)
    require(x.ndim == 1 and len(x) >= WIDTH and np.isfinite(x).all(), "Invalid series")
    return np.convolve(x, np.ones(WIDTH) / WIDTH, mode="valid")


def deficit(ratios):
    """End frame of the first window in the final streak below half, if sustained."""
    require(np.isfinite(ratios).all(), "Missing flux ratio")
    hits = np.flatnonzero(np.asarray(ratios) >= 0.5)
    index = 0 if not len(hits) else int(hits[-1]) + 1
    return index + WIDTH if len(ratios) - index >= 50 else None


def traces(z):
    # The true trace includes frame 0, the cold forecast starts with frame 1.
    a, b = z["cold_trace"], z["truth_trace"][1:]
    last = len(a)
    require(a.shape == b.shape == (last, 3, len(sm.TRACE)), "Trace coverage")
    require(tuple(z["channels"]) == sm.TRACE and tuple(z["metrics"]) == sm.METRICS, "Channels")
    np.testing.assert_array_equal(z["frame"], np.arange(last + 1))
    np.testing.assert_array_equal(z["cells"], sm.INTERIOR)
    require(last >= 558 and np.max(np.abs(z["time_s"] * 1e6 - 2 * z["frame"])) < 1, "Clock")
    revisions = np.flatnonzero(z["revision"][1:] != z["revision"][:-1]) + 1
    require(len(revisions) == 1, "Revision count")
    curve = {}
    for name in ("exb_turb", "ne_rms", "phi_rms", "ne"):
        j = sm.TRACE.index(name)
        x, y = (s[:, 1, j] for s in (a, b))
        if name.endswith("_rms"):
            x, y = np.sqrt(trailing(x**2)), np.sqrt(trailing(y**2))
        else:
            x, y = trailing(x), trailing(y)
        require((y > 0).all(), "Nonpositive reference window")
        curve[name] = x / y
    flux = curve["exb_turb"]
    timing = {"last_frame": last, "revision_frame": int(revisions[0]), "deficit_end": deficit(flux)}
    j = sm.METRICS.index("exb_turb")
    for window, end in (("age", 499), ("tail", last)):
        x, y = (z[f"{window}_{k}_values"][j, 11] for k in ("C", "B"))
        require(np.isfinite([x, y]).all() and y > 0, "Official flux unavailable")
        timing[window + "_trace"] = flux[end - WIDTH]
        timing[window + "_official"] = x / y
    ends = set(range(WIDTH, last + 1, 10)) | {499, 558, last}
    if last >= 972:
        ends.add(972)
    windows = [{"end": t, **{k: x[t - WIDTH] for k, x in curve.items()}} for t in sorted(ends)]
    return timing, windows


def verified(folder, model, proof):
    def path(name, *, warm=False):
        p = folder / ("fields" if warm else "evidence") / model / name
        exports.verify_file(p, proof[f"{model}/{name}"])
        return p

    return path


def export(sources, truth, dest):
    roster = exports.cohort("validation")
    reference, scale = {}, None
    weights, timings, windows = [], [], []
    for root, model in zip(sources, MODELS, strict=True):
        report = root / "w01/result.json"
        published = json.loads(report.read_bytes())
        require(
            exports.digest(report) == endpoints.read(root / "w01/mirrored.json")["result"]
            and published["status"] == "complete",
            "Publication",
        )
        path = verified(root / "post", model, published["artifacts"])
        ident = endpoints.read(path("identity.json"))
        terminal = endpoints.read(path("selection.json"))["terminal"]
        require(
            ident["split"] == exports.PIN
            and ident["settings"]["run"] == model
            and ident["panel"] == "train220"
            and terminal["step"] == 400000,
            "Wrong endpoint",
        )
        require(tuple(ident["field_order"]) == tuple(data.FIELDS), "Field order")
        fields = ident["transforms"]["fields"]
        if scale is None:
            scale = fields
        require(fields == scale, "Transforms changed")
        transform = stats.Transform(**{k: np.array(v) for k, v in fields.items()})
        for case, marker in zip(roster, ident["settings"]["validation_markers"], strict=True):
            sid = case.sid
            key = {
                "model": model,
                "run": sid,
                "kappa": case.kappa,
                "delta": case.delta,
                "power_MW": case.power,
            }
            with np.load(path(f"metrics/{sid}.npz"), allow_pickle=False) as z:
                require(str(z["sid"]) == sid and str(z["marker"]) == marker, "Metric identity")
                common = (marker, z["frame"], z["time_s"], z["revision"], z["truth_trace"])
                for x, y in zip(common, reference.setdefault(sid, common), strict=True):
                    np.testing.assert_array_equal(x, y)
                timing, history = traces(z)
                timings.append(key | timing)
                windows.extend(key | row for row in history)
            with np.load(path(f"warm/{sid}.npz", warm=True), allow_pickle=False) as warm:
                require(
                    str(warm["sid"]) == sid
                    and str(warm["marker"]) == marker
                    and str(warm["checkpoint"]) == model
                    and str(warm["sha256"]) == terminal["checkpoint_sha256"]
                    and not str(warm["failure"]),
                    "Warm identity",
                )
                np.testing.assert_array_equal(warm["frame"], common[1][-100:])
                np.testing.assert_array_equal(warm["time_s"], common[2][-100:])
                require(warm["origin"] == common[1][-101], "Warm origin")
                pred = warm["standardized"][0]
            file = truth / sid / "truth.npy"
            proof = endpoints.read(file.parent / "proof.json")
            require(
                proof["marker"] == marker and exports.digest(file) == proof["truth"], "Truth identity"
            )
            values = np.load(file, mmap_mode="r", allow_pickle=False)
            require(values.shape == (200, 9, *data.GRID), "Truth tail")
            y = values[-100].astype(float)
            # Independently match each cached truth frame to the archived +2 µs report.
            report = endpoints.read(path(f"physics/{sid}.json"))
            require(report["checkpoint_sha256"] == terminal["checkpoint_sha256"], "Replay weights")
            warm_score = report["windows"]["warm"]
            require(warm_score["start"] == common[1][-100] and not warm_score["failure"], "Warm window")
            first = warm_score["horizon"]["leads"][0]
            require(first["lead_us"] == 2, "Wrong forecast lead")
            scale_grid = transform.std[:, None, None, None]
            output = pred * scale_grid + transform.mean[:, None, None, None]
            squared = ((output - y) / scale_grid) ** 2
            np.testing.assert_allclose(squared.mean((2, 3)), first["radial_mse"], rtol=1e-10)
            weights.extend(key | r for r in shares(pred, transform.apply(y, 0), y[0]))
    dest.mkdir(exist_ok=False, parents=True)
    for stem, rows in (("weights", weights), ("timing", timings), ("windows", windows)):
        endpoints.write(dest / f"{stem}.csv", rows)
        print(stem, len(rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", nargs=4, type=Path, required=True)
    parser.add_argument("--truth", type=Path, required=True)
    parser.add_argument("--dest", type=Path, required=True)
    export(**vars(parser.parse_args()))
