"""Experiment 7: recover aligned Thomson histories from verified training/validation stores."""

import json
import os
from pathlib import Path

import numpy as np
import yaml
from energy_data import array
from filelock import FileLock

from tokop.cli.budget import atomic_json
from tokop.data.full import DATA, REPORT, load_data
from tokop.data.source import RAW, digest, store_digest
from tokop.metrics.pulses import RULES, band

ROOT = Path("artifacts/runs/next/history")
PUBLIC = Path("artifacts/next/07-history.json")
LENGTHS = (1, 3, 6, 10)


def history(t, x, origins):
    """Only grid times at or before each archived input. Pad unavailable prefix with NaN."""
    if (
        t.ndim != 1
        or not len(t)
        or not np.isfinite(t).all()
        or not np.allclose(np.diff(t), 0.005, atol=1e-9, rtol=0)
        or x.shape != (len(t), 120, 2)
    ):
        raise ValueError("Invalid 5 ms Thomson series")
    end = np.searchsorted(t, origins - 1e-9)
    if np.any(end >= len(t)) or not np.allclose(t[end], origins, rtol=0, atol=1e-9):
        raise ValueError("Missing or off-grid origin")
    index = end[:, None] - np.arange(9, -1, -1)
    return np.where((index >= 0)[:, :, None, None], x[index.clip(min=0)], np.nan), end


def recover(w, manifest):
    if (
        not np.array_equal(w.profile_t[:, 0], w.profile_t[:, 1])
        or not np.all(w.profile_t < w.t0[:, None])
        or not np.allclose(
            w.target_t, w.profile_t[:, None] + 0.005 * np.arange(1, 11)[None, :, None], atol=1e-9, rtol=0
        )
    ):
        raise ValueError("Wrong origin, cut or target grid")
    result = np.empty((len(w.t0), 10, 120, 2), dtype=np.float64)
    positions = np.empty(len(w.t0), dtype=int)
    ids = np.unique(w.shot_id)
    if not set(ids) <= set(manifest["train"] + manifest["val"]):
        raise ValueError("Outside permitted splits")
    for number, sid in enumerate(ids, 1):
        path = RAW / f"{sid}.zarr"
        if store_digest(path) != manifest["store_sha256"][str(sid)]:
            raise ValueError(f"{sid}: changed task store")
        meta = json.loads((path / ".zmetadata").read_text())["metadata"]

        def read(name, path=path, meta=meta):
            key = "thomson_scattering/" + name
            return array(path, key, meta[key + "/.zarray"])

        t = read("time")
        x = np.stack((read("t_e").T, read("n_e").T), axis=-1)
        rows = np.flatnonzero(w.shot_id == sid)
        if not (w.channel_coords[rows] == read("major_radius")).all():
            raise ValueError(f"{sid}: changed radius")
        result[rows], positions[rows] = history(t, x, w.profile_t[rows, 0])
        np.testing.assert_array_equal(result[rows, -1], w.profile_x[rows])
        # Each origin has its own future: corrupt both values and missingness beyond it.
        for idx in rows:
            end = positions[idx]
            changed = x.copy()
            tail = changed[end + 1 :]
            tail[:] = np.where(np.isfinite(tail), np.nan, 1e30)
            h, _ = history(t, changed, w.profile_t[idx : idx + 1, 0])
            np.testing.assert_array_equal(h[0], result[idx])
        if number % 500 == 0:
            print("Checked", number, "/", len(ids), "stores", flush=True)
    return result, positions


def coverage(h, positions):
    mask = np.isfinite(h)
    observed = mask.any(axis=2)
    result = {}
    for length in LENGTHS:
        window = observed[:, -length:]
        result[str(length)] = {
            "grid_available": int((positions >= length - 1).sum()),
            "all_frames_both_signals": int(window.all(axis=(1, 2)).sum()),
            "any_frame_any_signal": int(window.any(axis=(1, 2)).sum()),
            "no_origin_but_history": int((~observed[:, -1].any(axis=1) & window.any(axis=(1, 2))).sum()),
            "observed_fraction": mask[:, -length:].mean(axis=(0, 1, 2)).tolist(),
        }
    return result


def prepare():
    audit, train, selection, report, cases = load_data()
    manifest = json.loads((DATA / "manifest.json").read_text())
    out = {
        "manifest_sha256": audit["manifest_sha256"],
        "audit_sha256": digest(REPORT / "audit.json"),
        "script_sha256": digest(Path(__file__)),
        "splits": {},
    }
    cfg = yaml.safe_load(RULES.read_text())
    for name, w in {
        "train": train,
        "selection": selection,
        "report": report,
        **{k: v[0] for k, v in cases.items()},
    }.items():
        print("Checking", name, len(w.t0), "windows", flush=True)
        h, positions = recover(w, manifest)
        if name in cases:
            np.testing.assert_allclose(
                band(h[:, -6:, :, 0], w.channel_coords[0], cfg), cases[name][1], atol=1e-9, rtol=0
            )
        dest = ROOT / (name + ".npz")
        tmp = ROOT / (name + ".partial.npz")
        np.savez_compressed(tmp, history=h, shot=w.shot_id, origin=w.profile_t, position=positions)
        if dest.exists() and digest(tmp) != digest(dest):
            raise ValueError("History changed; preserve previous data")
        tmp.replace(dest)
        out["splits"][name] = {
            "shots": len(set(w.shot_id)),
            "windows": len(w.t0),
            "coverage": coverage(h, positions),
            "sha256": digest(dest),
        }
        print(name, out["splits"][name], flush=True)
        del h
    atomic_json(PUBLIC, out)


if __name__ == "__main__":
    os.umask(0o077)
    ROOT.mkdir(parents=True, exist_ok=True)
    with FileLock(ROOT / "prepare.lock", timeout=0):
        prepare()
