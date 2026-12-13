"""M-0. Compact training-only assembly with no dependence of input rows on EFIT labels."""

import argparse
import json
import os
from collections import Counter
from pathlib import Path

import m_data as m
import m_zero as audit
import numpy as np
from energy_geometry import Exclude
from filelock import FileLock

from tokop.cli.budget import atomic_json
from tokop.data.source import digest

HISTORY = Path("artifacts/runs/next/history")
HISTORY_META = Path("artifacts/next/07-history.json")
K = 32


def load_history(split):
    path = HISTORY / f"{split}.npz"
    meta = json.loads(HISTORY_META.read_text())
    if (
        digest(m.REPORT / "audit.json") != meta["audit_sha256"]
        or digest(path) != meta["splits"][split]["sha256"]
    ):
        raise ValueError("Wrong histories")
    with np.load(path) as arrays:
        return arrays["shot"], arrays["origin"]


def boundary(points, ref):
    """Fixed arc-length samples of the true contour, in grid_sample (R,Z) coordinates."""
    points = np.vstack([points, points[0]])
    distances = np.r_[0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=-1))]
    if distances[-1] <= 0 or not np.isfinite(distances[-1]):
        raise ValueError("Bad contour")
    at = np.arange(K) * distances[-1] / K
    out = []
    for i, k in enumerate(("r", "z")):
        grid = np.asarray(ref[k])
        if not np.allclose(np.diff(grid), grid[1] - grid[0], rtol=0, atol=1e-10):
            raise ValueError("Nonuniform target grid")
        x = np.interp(at, distances, points[:, i])
        out.append(2 * (x - grid[0]) / (grid[-1] - grid[0]) - 1)
    result = np.stack(out, -1)
    if np.max(abs(result)) > 1 + 1e-6:
        raise ValueError("Contour outside target grid")
    return result.clip(-1, 1)


def labels(eq, ref, ends):
    """Label row 0 is reserved for absent data. One copy per supported shot/frame."""
    rows = []
    bad = Counter()
    lookup = {} if eq is None else {int(t): j for j, t in enumerate(audit.ticks(eq["time"]))}
    idx = np.zeros(len(ends), dtype=np.int64)
    for i, end in enumerate(ends):
        if end not in lookup:
            bad["missing_grid"] += 1
            continue
        try:
            field, geometry, contour = audit.reference(eq, lookup[end])
        except Exclude as exc:
            bad[str(exc)] += 1
            continue
        rows.append((field.astype("f4"), geometry.astype("f4"), boundary(contour, ref).astype("f4")))
        idx[i] = len(rows)
    return rows, idx, bad


def prepare(ids, origin, index, ref):
    if not np.array_equal(origin[:, 0], origin[:, 1]):
        raise ValueError("Mismatched temperature and density clocks")
    ends = audit.ticks(origin[:, 0])[:, None] - np.arange(9, -1, -1) * audit.STEP
    sensors = np.empty((*ends.shape, 115), dtype="f4")
    lookup = np.zeros(ends.shape, dtype=np.int64)
    rows = [tuple(np.full(shape, np.nan, dtype="f4") for shape in ((65, 65), (3,), (K, 2)))]
    failed = Counter()
    for i, sid in enumerate(np.unique(ids), 1):
        sel = np.flatnonzero(ids == sid)
        times, take = np.unique(ends[sel].ravel(), return_inverse=True)
        d, a = audit.load_checked(sid, index)
        observed, _ = audit.sensors(d, a, ref, times)
        sensors[sel] = observed[take].reshape(len(sel), 10, 115)
        extra, local, bad = labels(audit.equilibrium(d, a, ref), ref, times)
        failed.update(bad)
        local[local > 0] += len(rows) - 1
        lookup[sel] = local[take].reshape(len(sel), 10)
        rows.extend(extra)
        if i % 250 == 0:
            print("Assembled", i, "shots", len(rows) - 1, "unique maps", flush=True)
    field, geom, contour = (np.stack(part) for part in zip(*rows, strict=True))
    return {
        "sensors": sensors,
        "map_index": lookup,
        "field": field,
        "geometry": geom,
        "contour": contour,
        "shot": ids,
        "origin": origin,
    }, dict(failed)


def normalizers(data, ref, basis):
    # Equal weight per unique supported shot-frame for label transforms, per used slot for sensors.
    sensor = data["sensors"].reshape(-1, 115).astype("f8")
    good = np.isfinite(sensor)
    n = good.sum(0)
    mean = np.where(good, sensor, 0.0).sum(0) / n.clip(min=1)
    std = np.sqrt((np.where(good, sensor - mean, 0.0) ** 2).sum(0) / n.clip(min=1))
    use = (n > 1) & (std > 1e-12)
    del sensor, good
    labels = data["field"][1:]
    if not len(labels):
        raise ValueError("No training equilibrium labels")
    spacing = np.array([np.diff(ref[k])[0] for k in ("z", "r")])
    count = 0
    sums = np.zeros(3)
    squares = np.zeros(3)
    projected = []
    for i in range(0, len(labels), 512):
        maps = labels[i : i + 512].astype("f8")
        projected.append(maps.reshape(len(maps), -1) @ basis.T)
        count += maps.size
        for j, x in enumerate((maps, *np.gradient(maps, *spacing, axis=(1, 2)))):
            sums[j] += x.sum()
            squares[j] += (x * x).sum()
    scales = np.sqrt(squares / count - (sums / count) ** 2)
    values = np.concatenate((np.concatenate(projected), data["geometry"][1:]), axis=1)
    return {
        "sensor_mean": mean,
        "sensor_std": np.where(use, std, 1.0),
        "sensor_use": use,
        "sensor_n": n,
        "basis": basis.astype("f4"),
        "mean": values.mean(0),
        "std": values.std(0),
        "field_scales": scales,
        "spacing": spacing,
    }


def write(path, payload):
    if path.exists():
        raise FileExistsError("Keep the original private payload")
    with path.with_suffix(".tmp").open("wb") as handle:
        np.savez(handle, **payload)
    path.with_suffix(".tmp").replace(path)
    return digest(path)


def source(stage):
    manifest = m.manifest()
    pilot = stage == "pilot"
    if stage not in ("pilot", "train", "validation"):
        raise ValueError(stage)
    check = json.loads((m.PUBLIC / ("M-0-audit.json" if pilot else "M-0-training.json")).read_text())
    expected = check["checks"]
    for field, path in (
        ("schema", audit.SCHEMA),
        ("basis", audit.BASIS),
        ("plan", audit.PLAN),
        ("code", Path(audit.__file__)),
        ("reader", Path(m.__file__)),
    ):
        if not check["passed"] or digest(path) != expected[field + "_sha256"]:
            raise ValueError("Revalidate M-0 inputs first")
    hashes = {}
    for cohort in ("development", "audit") if pilot else (stage,):
        idx = m.PRIVATE / f"sources-{cohort}.json"
        if cohort != "validation":
            report = json.loads(
                (m.PUBLIC / f"M-0-{'training' if cohort == 'train' else cohort}.json").read_text()
            )
            if digest(idx) != report["source_sha256"]:
                raise ValueError("Wrong source hashes")
        rows = json.loads(idx.read_text())
        if rows["manifest_sha256"] != digest(m.DATA / "manifest.json"):
            raise ValueError("Wrong membership")
        hashes.update(rows["hashes"])
    ids = manifest["train"][:100] if pilot else m.members(manifest, stage)
    if set(map(int, hashes)) != set(ids):
        raise ValueError("Changed cohort")
    return {"hashes": hashes}, manifest


def run(stage):
    index, manifest = source(stage)
    ref = json.loads(audit.SCHEMA.read_text())
    root = m.PRIVATE / "payload" / stage
    root.mkdir(exist_ok=True, parents=True)
    out = {"stage": stage, "code_sha256": digest(Path(__file__)), "splits": {}}
    for split in (
        ("selection", "report", "isolated", "sustained") if stage == "validation" else ("train",)
    ):
        ids, origin = load_history(split)
        if stage == "pilot":
            mask = np.isin(ids, manifest["train"][:100])
            ids, origin = ids[mask], origin[mask]
        if not set(map(str, ids)) <= index["hashes"].keys():
            raise ValueError("Wrong shot IDs")
        if split == "train":
            np.testing.assert_array_equal(ids, np.repeat(manifest["train"][: len(ids) // 10], 10))
        data, bad = prepare(ids, origin, index, ref)
        if split == "train":
            stats = normalizers(data, ref, np.load(audit.BASIS, allow_pickle=False))
            out["stats_sha256"] = write(root / "stats.npz", stats)
            out["usable_sensors"] = int(stats["sensor_use"].sum())
        out["splits"][split] = {
            "windows": len(ids),
            "shots": len(set(ids)),
            "labeled_origins": int((data["map_index"][:, -1] > 0).sum()),
            "unique_fields": len(data["field"]) - 1,
            "unique_rejected": bad,
            "sha256": write(root / f"{split}.npz", data),
        }
        print(split, out["splits"][split], flush=True)
        del data
    atomic_json(root / "summary.json", out)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("pilot", "train", "validation"))
    args = parser.parse_args()
    with FileLock(m.PRIVATE / "payload.lock", timeout=0):
        run(args.stage)
