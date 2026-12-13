"""M-0. Audit named, causal sensor summaries and the floor of a fixed magnetic readout."""

import argparse
import json
import os
from collections import Counter
from pathlib import Path

import m_data as m
import numpy as np
import yaml
from energy_geometry import Exclude, mapping
from filelock import FileLock
from scipy.fft import dctn, idctn

from tokop.cli.budget import atomic_json
from tokop.data.source import digest

PLAN = Path("configs/m1.yaml")
BASIS = m.PRIVATE / "flux-basis.npy"
SCHEMA = m.PRIVATE / "channels.json"
STEP = 5_000_000
CLOCK = (0, 0, 0, 0, 1, 2, 2, 3)
CADENCE = (200000, 20000, 250000, 250000)
UNIT = ("Wb", "T", "T", "T", None, "A", "A", "A")


def ticks(t):
    if not np.isfinite(t).all():
        raise ValueError("Nonfinite timestamps")
    return np.rint(t * 1e9).astype(np.int64)


def trailing(t, values, ends, dt):
    """Integer ns remove sub-picosecond floating clock drift. Bins (t−5 ms,t]."""
    time = ticks(t)
    if (
        time.ndim != 1
        or not len(time)
        or not np.all(np.diff(time) == dt)
        or values.ndim != 2
        or values.shape[1] != len(time)
        or STEP % dt
    ):
        raise ValueError("Unexpected magnetic cadence or layout")
    # Index the actual bins, not a centered rolling average across the cut.
    end = np.searchsorted(time, ends, side="right")
    start = np.searchsorted(time, ends - STEP, side="right")
    ix = end[..., None] - 1 - np.arange(STEP // dt)
    valid = ix >= start[..., None]
    x = values.T[ix.clip(min=0)]
    good = np.isfinite(x) & valid[..., None]
    count = good.sum(axis=-2)
    mean = np.where(good, x, 0.0).sum(axis=-2) / count.clip(min=1)
    return np.where(2 * count >= STEP // dt, mean, np.nan)


def schema(d):
    channels = {k: d[k].tolist() for k in m.CHANNELS}
    if sum(map(len, channels.values())) != 113 or any(len(set(v)) != len(v) for v in channels.values()):
        raise ValueError("Unexpected canonical channels")
    return {
        "channels": channels,
        "r": d["equilibrium/major_radius"].tolist(),
        "z": d["equilibrium/z"].tolist(),
    }


def clock_verified(d, attrs, clock):
    if attrs[clock].get("units") == "s":
        return True
    # Some saddle clocks are marked 'S'. Accept only on independent timestamp agreement.
    main = m.CLOCKS[0]
    return (
        clock == m.CLOCKS[1]
        and attrs[clock].get("units") == "S"
        and main in d
        and attrs[main].get("units") == "s"
        and np.array_equal(ticks(d[clock][::10]), ticks(d[main]))
    )


def sensors(d, attrs, ref, ends):
    result = []
    missing = []
    for i, k in enumerate(m.FIELDS):
        clock = m.CLOCKS[CLOCK[i]]
        ch = m.CHANNELS[i] if i < len(m.CHANNELS) else None
        expected = ref["channels"][ch] if ch else [k]
        group = np.full((*ends.shape, len(expected)), np.nan)
        result.append(group)
        if k not in d or clock not in d or (ch and ch not in d):
            missing.append(k)
            continue
        dims = ([ch.split("/")[1]] if ch else []) + [clock.split("/")[1]]
        if attrs[k]["_ARRAY_DIMENSIONS"] != dims:
            raise ValueError(f"Unverified layout: {k} {attrs[k]}")
        # A missing unit is not evidence that a reading is in the expected SI scale.
        # Saddle samples are the only explicitly unitless diagnostic in the schema.
        if (UNIT[i] and not attrs[k].get("units")) or not attrs[clock].get("units"):
            missing.append(k + ":missing_unit")
            continue
        if attrs[k].get("units") != UNIT[i] or not clock_verified(d, attrs, clock):
            raise ValueError(f"Unverified units: {k} {attrs[k]}")
        names = d[ch].tolist() if ch else [k]
        if len(set(names)) != len(names) or len(names) != np.atleast_2d(d[k]).shape[0]:
            raise ValueError("Ambiguous sensor mapping")
        summary = trailing(d[clock], np.atleast_2d(d[k]), ends, CADENCE[CLOCK[i]])
        for j, name in enumerate(expected):
            if name in names:
                group[..., j] = summary[..., names.index(name)]
        if set(names) != set(expected):
            missing.append(k + ":partial")
    return np.concatenate(result, axis=-1), missing


def equilibrium(d, attrs, ref):
    if not set(m.EQUILIBRIUM) <= d.keys():
        return None
    for key in m.EQUILIBRIUM:
        unit = {"equilibrium/psi": "Wb / rad", "equilibrium/time": "s"}.get(key, "m")
        if attrs[key].get("units") != unit:
            raise ValueError(f"Unknown equilibrium units for {key}")
    eq = {k.split("/")[1]: d[k] for k in m.EQUILIBRIUM}
    if (
        attrs["equilibrium/psi"]["_ARRAY_DIMENSIONS"] != ["z", "major_radius", "time"]
        or not np.array_equal(eq["major_radius"], ref["r"])
        or not np.array_equal(eq["z"], ref["z"])
        or not np.all(np.diff(ticks(eq["time"])) == STEP)
    ):
        raise ValueError("Incompatible equilibrium grid")
    return eq


def reference(eq, j):
    q = mapping(eq, j)
    psi = eq["psi"][:, :, j] - q.axis_psi
    if not np.isfinite(psi).all():
        raise Exclude("incomplete_field")
    return psi, np.array([q.axis_r, eq["magnetic_axis_z"][j], q.span]), q.boundary.vertices


def load_checked(sid, index):
    if digest(m.CACHE / f"{sid}.zip") != index["hashes"][str(sid)]:
        raise ValueError("Changed source")
    return m.load(sid)


def fit_basis(ids, index, size):
    """Only the fixed development shots. No validation fit, centering or gauge leakage."""
    ref = schema(load_checked(ids[0], index)[0])
    rows = []
    for sid in ids:
        eq = equilibrium(*load_checked(sid, index), ref)
        if eq is not None:
            for j in range(len(eq["time"])):
                try:
                    rows.append(reference(eq, j)[0].ravel())
                except Exclude:
                    continue
    matrix = np.stack(rows)
    if len(rows) < size:
        raise ValueError("Insufficient supported development frames")
    _, _, vt = np.linalg.svd(matrix, full_matrices=False)
    basis = vt[:size].copy()
    basis *= np.sign(basis[np.arange(size), np.abs(basis).argmax(1)])[:, None]
    np.testing.assert_allclose(basis @ basis.T, np.eye(size), atol=1e-10)
    atomic_json(SCHEMA, ref)
    with BASIS.with_suffix(".tmp").open("wb") as out:
        np.save(out, basis, allow_pickle=False)
    BASIS.with_suffix(".tmp").replace(BASIS)
    print("Fixed readout", basis.shape, "from", len(rows), "valid training frames", flush=True)
    return ref, basis


def errors(maps, recovered, ref):
    def ratio(a, b):
        axes = tuple(range(1, a.ndim))
        return np.sqrt(np.sum((a - b) ** 2, axis=axes) / np.sum(a**2, axis=axes).clip(min=1e-30))

    def grad(x):
        return np.stack(np.gradient(x, ref["z"], ref["r"], axis=(1, 2)), axis=1)

    return {
        "field": float(np.median(ratio(maps, recovered))),
        "gradient": float(np.median(ratio(grad(maps), grad(recovered)))),
    }


def measure(sid, index, ref, basis, ends, threshold):
    d, a = load_checked(sid, index)
    x, missing = sensors(d, a, ref, ends)
    support = np.isfinite(x).sum(-1)
    valid = support >= threshold
    eq = equilibrium(d, a, ref)
    labels = []
    field = np.zeros(len(ends), bool)
    failed = Counter()
    lookup = {} if eq is None else {int(t): j for j, t in enumerate(ticks(eq["time"]))}
    for i, end in enumerate(ends):
        if end not in lookup:
            failed["missing_grid"] += 1
            continue
        try:
            labels.append(reference(eq, lookup[end])[0])
            field[i] = True
        except Exclude as exc:
            failed[str(exc)] += 1
    row = {
        "origins": len(ends),
        "supported_sensors": int(valid.sum()),
        "valid_fields": len(labels),
        "joint": int(np.sum(valid & field)),
        "missing": missing,
        "rejected": dict(failed),
        "sensor_counts": support.tolist(),
    }
    if labels:
        target = np.stack(labels)
        flat = target.reshape(len(target), -1)
        recon = ((flat @ basis.T) @ basis).reshape(target.shape)
        row["svd"] = errors(target, recon, ref)
        cosine = dctn(target, axes=(1, 2), norm="ortho")[:, :16, :16]
        row["cosine"] = errors(target, idctn(cosine, axes=(1, 2), s=(65, 65), norm="ortho"), ref)
    return row


def summarize(rows, plan):
    out = {"shots": len(rows), "joint_shots": sum(r["joint"] > 0 for r in rows)}
    for k in ("origins", "supported_sensors", "valid_fields", "joint"):
        out[k] = sum(r[k] for r in rows)
    out["rejected"] = dict(sum((Counter(r["rejected"]) for r in rows), Counter()))
    out["missing_families"] = dict(Counter(k for r in rows for k in r["missing"]))
    out["median_sensors"] = float(np.median([r["sensor_counts"] for r in rows]))
    out["shots_with_fields"] = sum("svd" in r for r in rows)
    for basis in ("svd", "cosine"):
        out[basis] = {}
        for key in ("field", "gradient"):
            x = [r[basis][key] for r in rows if basis in r]
            out[basis][key] = np.quantile(x, [0.5, 0.9]).tolist() if x else [None, None]
    out["passed"] = bool(
        out["joint"] >= plan["min_joint_origins_fraction"] * out["origins"]
        and out["joint_shots"] >= plan["min_joint_shots_fraction"] * out["shots"]
        and out["svd"]["field"][0] <= plan["max_median_flux_relative_l2"]
        and out["svd"]["gradient"][0] <= plan["max_median_gradient_relative_l2"]
    )
    return out


def run(stage):
    plan = yaml.safe_load(PLAN.read_text())["input"]
    mfest = m.manifest()
    src = m.PRIVATE / f"sources-{stage}.json"
    idx = json.loads(src.read_text())
    ids = m.members(mfest, stage)
    if set(map(int, idx["hashes"])) != set(ids) or idx["manifest_sha256"] != digest(
        m.DATA / "manifest.json"
    ):
        raise ValueError("Unexpected cohort")
    if stage == "development" and not (BASIS.exists() or SCHEMA.exists()):
        ref, basis = fit_basis(ids, idx, plan["basis_size"])
    else:
        ref = json.loads(SCHEMA.read_text())
        basis = np.load(BASIS, allow_pickle=False)
    if stage == "train":
        ids = ids[100:]
    path = m.DATA / "train.npz"
    if digest(path) != json.loads((m.REPORT / "audit.json").read_text())["sha256"]["train.npz"]:
        raise ValueError("Wrong training store")
    with np.load(path) as arrays:
        np.testing.assert_array_equal(arrays["shot_id"], np.repeat(mfest["train"], 10))
        times = dict(zip(mfest["train"], ticks(arrays["profile_t"][:, 0]).reshape(-1, 10), strict=True))
    checks = {
        "plan_sha256": digest(PLAN),
        "schema_sha256": digest(SCHEMA),
        "basis_sha256": digest(BASIS),
        "code_sha256": digest(Path(__file__)),
        "reader_sha256": digest(Path(m.__file__)),
    }
    if stage != "development":
        prior = json.loads((m.PUBLIC / "M-0-development.json").read_text())
        if prior["checks"] != checks:
            raise ValueError("Changed development audit")
    rows = {}
    for i, sid in enumerate(ids, 1):
        try:
            rows[str(sid)] = measure(sid, idx, ref, basis, times[sid], plan["minimum_sensors"])
        except (ValueError, KeyError):
            print("Review shot", sid, flush=True)
            raise
        if i % 100 == 0:
            print("Measured", i, "of", len(ids), flush=True)
    result = summarize(list(rows.values()), plan)
    result.update(checks=checks, source_sha256=digest(src), stage=stage)
    if stage == "development" and (m.PUBLIC / "M-0-development.json").exists():
        old = json.loads((m.PUBLIC / "M-0-development.json").read_text())
        old["checks"]["code_sha256"] = checks["code_sha256"]
        if result != old:
            raise ValueError("Recheck changed the development cohort, readout or estimates")
    print(result, flush=True)
    atomic_json(m.PRIVATE / f"floor-{stage}.json", rows)
    name = "training" if stage == "train" else stage
    if stage == "train" and not result["passed"]:
        name = "training-failed"
    atomic_json(m.PUBLIC / f"M-0-{name}.json", result)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("development", "audit", "train"))
    args = parser.parse_args()
    with FileLock(m.PRIVATE / "audit.lock", timeout=0):
        run(args.stage)
