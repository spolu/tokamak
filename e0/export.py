"""Reduce a verified training tar to three distinct array bundles. Private output only."""

import argparse
import os
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import postgkyl

from e0.catalog import BM, REQUIRED, SPECIES, Archive, capture_row
from e0.fetch import atomic
from e0.manifest import digest
from e0.physics import CORE, MASS, UNITS, average, core_fields, drift, moments

GEO = {"jacobgeo": 1, "bmag": 1, "bmag_corn": 1, "b_i": 3, "mapc2p": 3, "gij": 6, "cmag": 1, "B3": 1}
MOMENTS = {
    "M0": "m^-3",
    "M1": "m^-2 s^-1",
    "M2": "m^-1 s^-2",
    "M2par": "m^-1 s^-2",
    "M2perp": "m^-1 s^-2",
    "M3par": "10^30 s^-3",
    "M3perp": "10^30 s^-3",
}
TRANSPORT = {"vr": "m/s", "Gamma": "m^-2 s^-1", "thermal": "W/m^2"}


def array_file(path, shape):
    if path.exists():
        raise FileExistsError(path)
    return np.lib.format.open_memmap(path, mode="w+", dtype="<f4", shape=shape)


def relative(a, b):
    diff = np.asarray(a, dtype="f8") - b
    den = np.sqrt(np.mean(np.square(b, dtype="f8")))
    return float(np.sqrt(np.mean(diff**2)) / max(den, 1e-100))


def compare(recon, truth):
    # Use one scale per physical component, never mix densities with temperatures.
    if truth.shape != recon.shape or truth.shape[-1] % 8:
        raise ValueError("Mismatched moment layout")
    n = truth.shape[-1] // 8
    return [
        relative(a, b)
        for a, b in zip(np.split(recon, n, axis=-1), np.split(truth, n, axis=-1), strict=True)
    ]


def check_grid(a, keys):
    grid = a.layouts["field"]
    for key in keys:
        obj = a.layouts[key]
        if any(obj[f] != grid[f] for f in ("cells", "lower", "upper", "basis", "order")):
            raise ValueError(f"Unsupported grid: {key}")
    return tuple(grid["cells"])


def geometry(a, root):
    check_grid(a, GEO)
    dg = {}
    out = {}
    for k, n in GEO.items():
        axes, data = a.read(k)
        if data.shape[-1] != n * 8:
            raise ValueError(f"Unexpected component count: {k}")
        dg[k] = data
        out[k] = average(data) if n > 1 else average(data)[0]
    np.savez(
        root / "geometry.npz",
        **{k: v.astype("<f4") for k, v in out.items()},
        x=axes[0],
        y=axes[1],
        z=axes[2],
    )
    return dg, out, [axis[1] - axis[0] for axis in axes]


def kinetic(a, root, geo, ktimes):
    shape = tuple(a.layouts["elc"]["cells"])
    data = array_file(root / "distribution.npy", (len(ktimes), 2, *shape))
    errors = defaultdict(list)
    scales = defaultdict(list)
    maps = {}
    missing = []
    for c, s in enumerate(SPECIES):
        vel, vm = a.read(s + "_mapc2p_vel")
        if vm.shape != (12, 8, 4):
            raise ValueError("Expected mapped P1 velocity grid")
        maps[s + "_map"] = vm
        dv = [x[1] - x[0] for x in vel]
        maps[s + "_vpar_edges"], maps[s + "_mu_edges"] = vel
        for k, frame in enumerate(ktimes):
            grids, f = a.read(s, frame)
            if not all(np.array_equal(x, y) for x, y in zip(grids[3:], vel, strict=True)):
                raise ValueError("Kinetic/velocity-map grid mismatch")
            with np.errstate(over="raise", invalid="raise"):
                data[k, c] = average(f, 5)[0]
            # The moment kernel fetches geo_corn.bmag, unlike the drift diagnostic.
            recovered = moments(f, vm, dv, geo["bmag_corn"], geo["jacobgeo"], MASS[s])
            del f
            for key, recon in recovered.items():
                field = f"{s}_{key}"
                if frame not in a.clocks[field]:
                    missing.append([field, frame])
                    continue
                if abs(a.clocks[field][frame] - ktimes[frame]) > 1e-12:
                    raise ValueError("Mismatched snapshot clock")
                _, truth = a.read(field, frame)
                for idx, err in enumerate(compare(recon, truth)):
                    label = f"{field}:{idx}"
                    errors[label].append([frame, err])
                    modes = slice(8 * idx, 8 * (idx + 1))
                    ref = truth[..., modes]
                    residual = recon[..., modes] - ref
                    scales[label].append(
                        [frame, float(np.sqrt(np.mean(residual**2))), float(np.sqrt(np.mean(ref**2)))]
                    )
            if k % 10 == 0:
                print(time.ctime(), s, k + 1, "of", len(ktimes), flush=True)
    data.flush()
    np.savez(root / "velocity.npz", **maps)
    atomic(
        root / "index.json",
        {
            "species": SPECIES,
            "frame": list(ktimes),
            "revision": [a.revisions[i] for i in ktimes],
            "time_s": list(ktimes.values()),
            "convention": "DG constant coefficient / sqrt(32); native mapped distribution including phase-space Jacobian, not unweighted f. Velocity map coefficients are native 1D P1 pairs in m/s and J/T; grid edges are computational coordinates.",
        },
    )
    return {
        "relative_DG_L2": errors,
        "frame_error_rms_reference_rms": scales,
        "missing_comparisons": missing,
    }


def extra_channels(a):
    channels = {}
    for s in SPECIES:
        for k, unit in MOMENTS.items():
            channels[f"{s}_{k}"] = [unit]
        for src in ("", "source_"):
            key = f"{s}_{src}HamiltonianMoments"
            if key not in a.layouts:
                raise ValueError(f"Missing Hamiltonian diagnostics: {key}")
            # Gkeyll only removes the configuration Jacobian from component zero.
            suffix = " s^-1" if src else ""
            channels[key] = [unit + suffix for unit in ("m^-3", "Jgeo kg m^-2 s^-1", "Jgeo J m^-3")]
    return channels


def latest_branch(times):
    """Keep strictly increasing samples on the last written branch. Preserve raw rows too.

    A new write at t supersedes earlier records at or after t, not just exact
    duplicates. Sorting the timestamps would interleave different continuations.
    """
    times = np.asarray(times)
    if times.ndim != 1 or len(times) < 2 or not np.isfinite(times).all():
        raise ValueError("Invalid integrated time axis")
    future = np.minimum.accumulate(times[::-1])[::-1]
    mask = np.r_[times[:-1] < future[1:], True]
    if mask.sum() < 2:
        raise ValueError("No forward branch in time series")
    return mask


def series(a, root):
    directory = root / "series"
    directory.mkdir()
    info = {}
    for key, item in a.layouts.items():
        if item["type"] != 2:
            continue
        axes, data = a.read(key)
        times = axes[0]
        if not np.isfinite(times).all() or len(times) < 2:
            raise ValueError(f"Invalid series clock {key}")
        mask = latest_branch(times)
        np.savez(directory / (key + ".npz"), time_s=times, values=data, latest_branch=mask)
        dt = np.diff(times)
        active_dt = np.diff(times[mask])
        duplicates = np.flatnonzero(dt == 0)
        info[key] = {
            "rows": len(times),
            "components": data.shape[1],
            "first_s": float(times[0]),
            "last_s": float(times[-1]),
            "dt_med_s": float(np.median(dt)),
            "non_increasing": np.flatnonzero(dt <= 0).tolist(),
            "equal_time_different_values": int(
                np.sum(np.any(data[duplicates] != data[duplicates + 1], axis=1))
            ),
            "rewinds": np.flatnonzero(dt < 0).tolist(),
            "latest_rows": int(mask.sum()),
            "latest_dt_min_med_max_s": np.quantile(active_dt, [0, 0.5, 1.0]).tolist(),
            "latest_gaps": np.flatnonzero(active_dt > 1.5 * np.median(active_dt)).tolist(),
            "gaps": np.flatnonzero(dt > 1.5 * np.median(dt)).tolist(),
        }
    if not info:
        raise ValueError("No integrated time series")
    return info


def spectral(x):
    centered = x - x.mean(axis=-2, keepdims=True)
    return np.mean(abs(np.fft.rfft(centered, axis=-2)) ** 2, axis=(0, -1))


def fields(a, core, extended, times, geo, spacing):
    channels = extra_channels(a)
    shape = check_grid(a, channels)
    labels = [(k, i, u) for k, units in channels.items() for i, u in enumerate(units)]
    labels.extend((s + "_" + k, 0, unit) for s in SPECIES for k, unit in TRANSPORT.items())
    x = array_file(core / "fields.npy", (len(times), 9, *shape))
    y = array_file(extended / "fields.npy", (len(times), len(labels), *shape))
    stats = defaultdict(list)
    unavailable = []
    args = (geo["b_i"], geo["bmag"], geo["jacobgeo"], *spacing[1:])
    lowargs = tuple(v.astype("<f4").astype("f8") for v in args[:3]) + args[3:]
    for j, (frame, t) in enumerate(times.items()):
        src = {key: a.read(key, frame)[1] for key in REQUIRED}
        native = core_fields(src["elc_" + BM], src["ion_" + BM], src["field"])
        x[j] = native
        if not np.isfinite(x[j]).all():
            raise ValueError("Invalid nine-field reduction")
        obs = {}
        for k, units in channels.items():
            if frame not in a.clocks[k]:
                unavailable.append([k, frame])
                obs[k] = np.full((len(units), *shape), np.nan)
                continue
            if abs(a.clocks[k][frame] - t) > 1e-12:
                raise ValueError("Mismatched moment clock")
            vals = average(a.read(k, frame)[1])
            if vals.shape != (len(units), *shape):
                raise ValueError(f"Unexpected moment count {k}")
            # n_e v_th,e^3 can exceed the float32 range in SI. Record the scale in the index.
            if k.endswith(("_M3par", "_M3perp")):
                vals *= 1e-30
            obs[k] = vals
        for c, s in enumerate(SPECIES):
            if np.isfinite(obs[s + "_M0"]).all():
                stats[s + "_density"].append(relative(obs[s + "_M0"][0], native[c]))
        ref = drift(native, *args)
        rec = drift(x[j].astype("f8"), *lowargs)
        for k, v in ref.items():
            obs[k] = v[None]
            stats[k].append(relative(rec[k], v))
        with np.errstate(over="raise", invalid="raise"):
            for i, (k, comp, _) in enumerate(labels):
                y[j, i] = obs[k][comp]
        if j % 20 == 0:
            for k, channel in enumerate(CORE):
                stats["spectrum_" + channel].append(
                    relative(spectral(x[j, k].astype("f8")), spectral(native[k]))
                )
        if j % 100 == 0:
            print(time.ctime(), "3D", j + 1, "of", len(times), flush=True)
    x.flush()
    y.flush()
    clocks = {
        "frame": list(times),
        "time_s": list(times.values()),
        "revision": [a.revisions[i] for i in times],
    }
    atomic(
        core / "index.json",
        {
            **clocks,
            "fields": CORE,
            "units": UNITS,
            "controls": {k: a.row[k] for k in ("kappa", "delta", "power_MW")},
            "grid": "cell averages; geometry.npz contains x,y,z edges in m,m,rad, bmag for drifts and bmag_corn for DG moments in T, b_i covariant unit-vector components, jacobgeo, mapc2p in m, gij, cmag and B3 in solver coordinates",
        },
    )
    atomic(
        extended / "index.json",
        {
            **clocks,
            "fields_component_units": labels,
            "missing": unavailable,
            "thermal": "instantaneous transported thermal energy; use covariance with signed Gamma for conductive heat",
            "time_series": series(a, extended),
        },
    )
    return {k: np.quantile(v, [0.5, 0.9, 1.0]).tolist() for k, v in stats.items()}


def bundle(path):
    files = {
        str(f.relative_to(path)): {"bytes": f.stat().st_size, "sha256": digest(f)}
        for f in sorted(path.rglob("*"))
        if f.is_file()
    }
    return {"bytes": sum(x["bytes"] for x in files.values()), "files": files}


def export(
    path, dest, temp=None, *, extension=False, validation=False, prefix=None, before_reduce=None
):
    """Allow a parallel pilot to check its catalog and wait for the first run's approval."""
    sid = capture_row(path.stem, extension=extension, validation=validation)["id"]
    final = dest / sid
    root = dest / (sid + ".partial")
    if final.exists() or root.exists():
        raise FileExistsError("Refuse to overwrite an export")
    root.mkdir(parents=True, mode=0o700)
    core, extra, phase = [root / k for k in ("core", "extended", "kinetic")]
    for d in (core, extra, phase):
        d.mkdir()
    start = time.monotonic()
    with Archive(path, temp=temp, extension=extension, validation=validation, prefix=prefix) as a:
        atomic(root / "catalog.json", a.inventory())
        times, ktimes, clocks = a.check()
        dg, geo, spacing = geometry(a, core)
        indexed = time.monotonic()
        print(time.ctime(), sid, len(times), len(ktimes), "indexed", flush=True)
        if before_reduce is not None:
            before_reduce(a, clocks)
        admitted = time.monotonic()
        quality = kinetic(a, phase, dg, ktimes)
        atomic(root / "reconstruction.json", quality)
        reduced = time.monotonic()
        errors = fields(a, core, extra, times, geo, spacing)
        decoded = time.monotonic()
        payload = {d.name: bundle(d) for d in (core, extra, phase)}
        report = {
            "id": sid,
            "postgkyl": postgkyl.__version__,
            "capture": a.marker,
            "clocks": clocks,
            "exports": payload,
            "catalog_sha256": digest(root / "catalog.json"),
            "reconstruction_sha256": digest(root / "reconstruction.json"),
            "roundtrip_relative_p50_p90_max": errors,
            "elapsed_s": {
                "hash_index_geometry": indexed - start,
                "preflight": admitted - indexed,
                "kinetic": reduced - admitted,
                "fields_series": decoded - reduced,
                "hash_exports": time.monotonic() - decoded,
            },
            "status": "extracted; requires independent review",
        }
        atomic(root / "report.json", report)
    root.rename(final)
    print(time.ctime(), sid, "extracted for review", flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--temp", type=Path)
    p.add_argument("--prefix", type=Path, help="Read-only original prefix for a .suffix capture")
    args = p.parse_args()
    export(args.path, args.dest, args.temp, prefix=args.prefix)
