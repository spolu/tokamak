"""E0: localize validation persistence error without fitting a predictor or changing the score."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.fft import dct

from e0 import moment9, review, scorecard
from e0.manifest import digest
from e0.physics import EV
from e0.reference import HISTORY, WINDOW, forecast_targets

ELECTRON = moment9.FIELDS.index("elc_M1")
ION = moment9.FIELDS.index("ion_M1")
SHAPE = (36, 24, 16)


def power(x):
    return float(np.mean(np.square(x), dtype=np.float64))


def split(delta):
    """Orthogonal projections in E1's uniform cell measure, not Jacobian-weighted transport."""
    mean = delta.mean(axis=-2, keepdims=True)
    total, zero, rest = power(delta), power(mean), power(delta - mean)
    np.testing.assert_allclose(zero + rest, total, rtol=2e-12, atol=0)
    return np.array([total, zero, rest])


def movement(x):
    """Time-varying power and one-step cross moment with identical endpoint weights."""
    a, b = x[:-1], x[1:]
    center = (a.mean(axis=0) + b.mean(axis=0)) / 2
    a, b = a - center, b - center
    variance = (power(a) + power(b)) / 2
    covariance = float(np.mean(a * b))
    mse = split(b - a)
    np.testing.assert_allclose(mse[0], 2 * (variance - covariance), rtol=2e-11, atol=1e-14)
    return np.array([*mse, variance, covariance])


def modes(delta):
    """Per-harmonic contributions to MSE. Account for the real Nyquist mode only once."""
    bins = np.fft.rfft(delta, axis=-2, norm="forward")
    energy = np.mean(abs(bins) ** 2, axis=(0, 1, 3))
    energy[1 : None if delta.shape[-2] % 2 else -1] *= 2
    np.testing.assert_allclose(energy.sum(), power(delta), rtol=2e-12)
    return energy


def time_bands(x):
    """Four bands of nonperiodic time variation and its exact first-difference cost."""
    # The DCT-II diagonalizes the path-graph Laplacian: no artificial last-to-first step.
    n = len(x)
    coeff = dct(x, axis=0, type=2, norm="ortho", workers=1)
    energy = np.mean(coeff[1:] ** 2, axis=(1, 2, 3))
    freq = np.arange(1, n) / n  # fraction of nominal Nyquist, not a physical wave frequency
    weight = 4 * np.sin(np.pi * freq / 2) ** 2
    bands = (freq * 4).astype(int)
    density = np.bincount(bands, weights=energy / n, minlength=4)
    error = np.bincount(bands, weights=weight * energy / (n - 1), minlength=4)
    np.testing.assert_allclose(error.sum(), power(np.diff(x, axis=0)), rtol=2e-11, atol=1e-14)
    return np.stack((density, error))


def phase_terms(x):
    """Lag-one complex cross power within each radius and y harmonic, pooled over t,z."""
    centered = x - (x[1:].mean(axis=0) + x[:-1].mean(axis=0)) / 2
    f = np.fft.rfft(centered, axis=2, norm="forward")
    cross = (f[1:] * f[:-1].conj()).mean(axis=(0, 3))
    avg = ((abs(f[1:]) ** 2 + abs(f[:-1]) ** 2) / 2).mean(axis=(0, 3))
    weights = np.full(f.shape[2], 2.0)
    weights[0] = 1
    if x.shape[2] % 2 == 0:
        weights[-1] = 1
    # The phase term is descriptive, not skill achievable by a predictor.
    angle = 2 * (abs(cross) - cross.real)
    remainder = 2 * (avg - abs(cross))
    result = np.stack((angle, remainder)) * weights / x.shape[1]
    np.testing.assert_allclose(result.sum(), power(np.diff(x, axis=0)), rtol=2e-11, atol=1e-14)
    return result


def mean_only(x):
    """Diagnostic: error after removing all y fluctuations of electron M1 from the copy."""
    previous, target = x[:-1], x[1:]
    mean = previous.mean(axis=2, keepdims=True)
    predicted_error = power(target - mean)
    a, b = previous - mean, target - target.mean(axis=2, keepdims=True)
    return np.array([predicted_error, power(a), power(b), float(np.mean(a * b))])


def localize(x, ion, frames, revisions, std):
    """Electron M1 only. x and ion are scaled; restore native units for the current identity."""
    de = np.diff(x, axis=0)
    di = np.diff(ion, axis=0) * (std[ION] / std[ELECTRON])
    change = de**2
    xz = change.mean(axis=(0, 2))
    profile = de.mean(axis=2) ** 2
    spec = modes(de)
    np.testing.assert_allclose(spec[0], profile.mean(), rtol=2e-12)
    frame_loss = change.mean(axis=(1, 2, 3))
    cross = revisions[1:] != revisions[:-1]
    first = frames[1:] < 50
    last = np.arange(len(de)) >= len(de) - 2 * WINDOW
    peak = np.argsort(frame_loss)[-int(np.ceil(len(de) / 100)) :]
    if not first.any() or len(de) < 2 * WINDOW or cross[-2 * WINDOW :].any():
        raise ValueError("Wrong transient or late-window support")
    regions = {
        "startup": first,
        "revision_boundary": cross,
        "final_400us": last,
        "top_1pct": np.isin(np.arange(len(de)), peak),
    }
    # Each entry is a contribution to the full within-run mean (not conditional on the mask).
    events = {k: [mask.mean(), frame_loss[mask].sum() / len(de)] for k, mask in regions.items()}
    phase = phase_terms(x)
    np.testing.assert_allclose(phase.sum(axis=(0, 1)), spec, rtol=2e-11, atol=1e-14)
    late = x[-2 * WINDOW - 1 :]
    return {
        "mode": spec,
        "phase": phase.sum(axis=1),
        "mean_only": mean_only(x),
        "late": split(np.diff(late, axis=0)),
        "late_mode": modes(np.diff(late, axis=0)),
        "late_time": time_bands(late),
        "radial": xz.mean(axis=1) / xz.shape[0],
        "parallel": xz.mean(axis=0) / xz.shape[1],
        "mean_radial": profile.mean(axis=(0, 2)) / xz.shape[0],
        "events": events,
        "current": [power(di - de), power(di), float(np.mean(di * de))],
    }


def analyze(view, frames, revisions, std):
    """One verified trajectory, one contiguous history. Preserve all eligible origins."""
    frames, revisions = np.asarray(frames), np.asarray(revisions)
    std = np.asarray(std, dtype=np.float64)
    if (
        view.shape != (len(frames), 9, *SHAPE)
        or std.shape != (9,)
        or not np.all(np.isfinite(std) & (std > 0))
        or revisions.shape != frames.shape
        or frames[0] != 0
        or not np.array_equal(
            np.flatnonzero(forecast_targets(frames)), np.arange(HISTORY - 1, len(frames) - 1)
        )
        or len(frames) < HISTORY + 2 * WINDOW
    ):
        raise ValueError("Expected the complete E0 grid, scales and consecutive frames")
    window = slice(HISTORY - 1, None)
    field = []
    regional = []
    late_mse = []
    bands = {}
    currents = {}
    for i in range(9):
        raw = view.core[window, 8] if i == 8 else view.extended[window, view.indices[i]]
        x = raw.astype(np.float64) / std[i]
        if not np.isfinite(x).all():
            raise ValueError("Nonfinite field")
        field.append(movement(x))
        # Equal cell weights. Surface at x=0.04 m: first third of the domain is inside.
        increments = np.diff(x, axis=0)
        radial = np.mean(increments**2, axis=(0, 2, 3)) / x.shape[1]
        regional.append([radial[: x.shape[1] // 3].sum(), radial[x.shape[1] // 3 :].sum()])
        late_mse.append(power(increments[-2 * WINDOW :]))
        del increments
        if i in (0, ELECTRON, ION, 8):
            bands[moment9.FIELDS[i]] = time_bands(x)
        if i in (ELECTRON, ION):
            currents[i] = x
    loc = localize(currents[ELECTRON], currents[ION], frames[window], revisions[window], std)
    return {
        "field": np.stack(field),
        "regional": regional,
        "late_mse": late_mse,
        "bands": bands,
        "origins": len(frames) - HISTORY,
        **loc,
    }


def run(folder, arrays, sid, std):
    """Bind arrays to the audited report, then reproduce all nine prior squared increments."""
    if sid not in scorecard.cohorts()[1]:
        raise ValueError("Not in validation")
    who, info = review.audit_export(folder, validation=True)
    if who != sid:
        raise ValueError("Mismatched validation run")
    root = folder / "summary"
    report = review.read(root / "report.json")
    grid = review.read(root / "catalog.json")["layouts"]["elc_M1"]
    if not (grid["lower"][0] == 0 and np.isclose(grid["upper"][0], 0.12)):
        raise ValueError("Unexpected radial extent")
    data, indices = [], []
    for bundle in ("core", "extended"):
        path = arrays / (bundle + ".npy")
        meta = report["exports"][bundle]["files"]["fields.npy"]
        if path.stat().st_size != meta["bytes"] or digest(path) != meta["sha256"]:
            raise ValueError("Unverified " + bundle)
        data.append(np.load(path, mmap_mode="r", allow_pickle=False))
        indices.append(review.read(root / (bundle + "-index.json")))
    view = moment9.Moment9(*data, *indices)
    result = analyze(view, indices[0]["frame"], indices[0]["revision"], std)
    with np.load(root / "reference.npz", allow_pickle=False) as ref:
        n = result["origins"] * np.prod(SHAPE)
        if n != ref["m9_forecast_cells"] or info["report"] != str(ref["report_hash"]):
            raise ValueError("Changed score support")
        expected = ref["m9_forecast_delta_squared"] / n / np.square(std)
        np.testing.assert_allclose(result["field"][:, 0], expected, rtol=2e-11)
    return result


def panel(rows, ids, std):
    """Average powers over runs first; ratios of these means preserve additive contributions."""
    if not ids or len(ids) != len(set(ids)) or not set(ids) <= rows.keys():
        raise ValueError("Missing or repeated runs")
    data = [rows[i] for i in ids]
    mse, zero, residual, variance, cov = np.mean([r["field"] for r in data], axis=0).T
    if np.any(variance <= 0) or np.any(mse <= 0):
        raise ValueError("Degenerate field")
    regional = np.mean([r["regional"] for r in data], axis=0)
    np.testing.assert_allclose(regional.sum(axis=1), mse, rtol=2e-11)
    late_mse = np.mean([r["late_mse"] for r in data], axis=0)
    electron = mse[ELECTRON]
    parts = {}
    for key in ("mode", "radial", "parallel", "mean_radial"):
        a = np.mean([r[key] for r in data], axis=0)
        np.testing.assert_allclose(
            a.sum(), zero[ELECTRON] if key == "mean_radial" else electron, rtol=2e-11
        )
        parts[key] = (a / electron).tolist()
    regions = {}
    for key in data[0]["events"]:
        freq, loss = np.mean([r["events"][key] for r in data], axis=0)
        regions[key] = {
            "support_share": float(freq),
            "error_share": float(loss / electron),
            "conditional_mse": float(loss / freq) if freq else None,
        }

    def band_shares(powers):
        v, error = np.mean(powers, axis=0)
        return {
            "variance": (v / v.sum()).tolist() if v.sum() else None,
            "mse": (error / error.sum()).tolist() if error.sum() else None,
        }

    phase, remainder = np.mean([r["phase"] for r in data], axis=0) / electron
    late, late_mean, _ = np.mean([r["late"] for r in data], axis=0)
    current, ion, cross = np.mean([r["current"] for r in data], axis=0)
    np.testing.assert_allclose(current, ion + electron - 2 * cross, rtol=2e-11)
    shares = [r["field"][ELECTRON, 1] / r["field"][ELECTRON, 0] for r in data]
    diagnostic, before, after, overlap = np.mean([r["mean_only"] for r in data], axis=0)
    np.testing.assert_allclose(diagnostic, zero[ELECTRON] + after, rtol=2e-11)
    np.testing.assert_allclose(residual[ELECTRON], before + after - 2 * overlap, rtol=2e-11, atol=1e-14)
    return {
        "runs": len(ids),
        "origins": sum(r["origins"] for r in data),
        "loss": float(mse.mean()),
        "mean_y_loss": float(zero.mean()),
        "fluctuation_loss": float(residual.mean()),
        "fields": {
            name: {
                "mse": float(mse[i]),
                "mean_y_mse": float(zero[i]),
                "fluctuation_mse": float(residual[i]),
                "inside_lcfs_contribution": float(regional[i, 0]),
                "outside_lcfs_contribution": float(regional[i, 1]),
                "final_200_mse": float(late_mse[i]),
                "temporal_variance": float(variance[i]),
                "lag_overlap": float(cov[i] / variance[i]),
            }
            for i, name in enumerate(moment9.FIELDS)
        },
        "electron_mean_y_share_min_median_max": np.quantile(shares, [0, 0.5, 1]).tolist(),
        "remove_electron_m1_fluctuations_only": {
            "loss": float((mse.sum() - electron + diagnostic) / len(mse)),
            "electron_mse": float(diagnostic),
            "target_fluctuation_power": float(after),
            "observed_fluctuation_lag_cosine": float(overlap / np.sqrt(before * after))
            if before and after
            else None,
            "runs_with_lower_loss": sum(int(r["mean_only"][0] < r["field"][ELECTRON, 0]) for r in data),
        },
        "electron_error_share": parts,
        "time": regions,
        "time_band_shares": {k: band_shares([r["bands"][k] for r in data]) for k in data[0]["bands"]},
        "electron_mode_phase_share": phase.tolist(),
        "electron_mode_remainder_share": remainder.tolist(),
        "final_200_targets": {
            "electron_mse": float(late),
            "mean_y_mse": float(late_mean),
            "mode_mse": np.mean([r["late_mode"] for r in data], axis=0).tolist(),
            "time_band_shares": band_shares([r["late_time"] for r in data]),
        },
        "parallel_current": {
            "increment_rms_A_m2": float(np.sqrt(current) * std[ELECTRON] * EV),
            "ion_to_electron_increment_rms": float(np.sqrt(ion / electron)),
            "species_increment_cosine": float(cross / np.sqrt(ion * electron)),
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summaries", type=Path)
    parser.add_argument("arrays", type=Path, help="<id>/{core,extended}.npy from the verified exports")
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    train, ids, groups = scorecard.cohorts()
    frozen = review.read(Path("results/E0/train32-scales.json"))
    if tuple(frozen["training_ids"]) != train or tuple(frozen["moment9"]["fields"]) != moment9.FIELDS:
        raise ValueError("Wrong training cohort or channel order")
    std = frozen["moment9"]["std"]
    rows = {}
    for sid in ids:
        rows[sid] = run(args.summaries / sid, args.arrays / sid, sid, std)
        print(sid, "verified", rows[sid]["origins"], "origins", flush=True)
    result = {k: panel(rows, v, std) for k, v in {"all": ids, **groups}.items()}
    payload = json.dumps(result, indent=2, allow_nan=False) + "\n"
    with args.out.open("x") as f:
        f.write(payload)


if __name__ == "__main__":
    main()
