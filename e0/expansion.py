"""E0 beyond train32: verified training archives only. No fitting or test access."""

import json
import resource
import shutil
import time
from pathlib import Path

import numpy as np

from e0 import export, moment9, reference, review
from e0.catalog import TrainingIncrement, capture_row
from e0.fetch import atomic
from e0.manifest import PIN, digest, runs
from e0.stage import stage
from e0.train32 import authorize


def pending(available, verified):
    """Plan from object metadata, not numeric ID ranges. Missing runs stay missing."""
    train = {r["id"]: r for r in runs() if r["geometry_role"] == "fit"}
    baseline = {i for i, r in train.items() if r["geometry_first_train_size"] <= 32}
    if not baseline <= verified <= train.keys() or not verified <= available:
        raise ValueError("Invalid training inventory or missing baseline")
    return sorted(
        (train[i] for i in (train.keys() & available) - verified),
        key=lambda r: (r["geometry_first_train_size"], -r["listed_bytes"], r["id"]),
    )


def stability(src, summary):
    """Same full-time midplane cutouts as the first 48 exports."""
    core, extended = (json.loads((src / k / "index.json").read_bytes()) for k in ("core", "extended"))
    x, y = (
        np.load(src / k / "fields.npy", mmap_mode="r", allow_pickle=False) for k in ("core", "extended")
    )
    fields = moment9.Moment9(x, y, core, extended)
    with np.load(src / "core/geometry.npz", allow_pickle=False) as g:
        ix, iz = reference.midplane(g["x"], g["z"])
        values = reference.plane(x, y, extended["fields_component_units"], g, ix, iz)
    with (summary / "stability.npz").open("xb") as out:
        np.savez(
            out,
            id=src.name,
            frame=core["frame"],
            time_s=core["time_s"],
            revision=core["revision"],
            moment9=fields.cut(slice(None), ix, iz),
            **values,
        )


def reduce(root: Path, source, url, evidence, guard):
    """One exclusive, already scheduled run. The caller supplies only a scoped read URL."""
    sid = source["id"]
    tier = TrainingIncrement(source["tier"])
    row = authorize(sid, *evidence, tier=tier)
    if (
        source["manifest"] != PIN
        or source["role"] != "fit"
        or source["bytes"] != row["listed_bytes"]
        or root.name != sid
    ):
        raise ValueError("Wrong training scope")
    guard()
    root.mkdir(mode=0o700)
    cap = stage(root, row, url, source["etag"], source["sha256"], review=evidence, tier=tier)
    dest = root / "reduced"
    src = dest / sid

    def ready(archive, clocks):
        guard()
        if archive.row != row or archive.marker != cap or len(archive.entries) <= 100:
            raise ValueError("Wrong archive identity")
        export.check_grid(archive, export.extra_channels(archive))
        atomic(
            dest / "indexed.json",
            {
                "id": sid,
                "cells": archive.layouts["field"]["cells"],
                "members": len(archive.entries),
                "core": clocks["core"],
                "kinetic": clocks["kinetic"],
                "switches": clocks["revision_start_frames"],
                "missing": {k: len(v) for k, v in clocks["missing_by_field"].items() if v},
                "sha256": source["sha256"],
            },
        )

    guard()
    export.export(root / (sid + ".tar"), dest, Path("/dev/shm"), extension=tier, before_reduce=ready)
    guard()
    summary = dest / "summary"
    summary.mkdir()
    report = json.loads((src / "report.json").read_bytes())
    if report["capture"] != cap:
        raise ValueError("Changed receipt")
    for key in ("report", "catalog", "reconstruction"):
        shutil.copyfile(src / (key + ".json"), summary / (key + ".json"))
    for key in review.BUNDLES:
        if export.bundle(src / key) != report["exports"][key]:
            raise ValueError("Bundle readback failed")
        shutil.copyfile(src / key / "index.json", summary / (key + "-index.json"))
    reference.prepare(src, summary / "reference.npz", extension=tier)
    stability(src, summary)
    atomic(
        dest / "checked.json",
        {
            "revision": source["recipe"],
            "role": "fit",
            "report_sha256": digest(summary / "report.json"),
            "reference_sha256": digest(summary / "reference.npz"),
            "checked": time.time(),
            "sizes": {k: v["bytes"] for k, v in report["exports"].items()},
            "stability_sha256": digest(summary / "stability.npz"),
            "peak_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        },
    )
    _, details = review.audit_export(dest, extension=tier)
    atomic(dest / "audit.json", details)
    guard()
    inspect(dest, source)


def inspect(folder, source):
    """Repeat on a separate machine before publishing any reduced arrays."""
    tier = TrainingIncrement(source["tier"])
    sid = source["id"]
    row = capture_row(sid, extension=tier)
    summary = folder / "summary"
    checked = json.loads((folder / "checked.json").read_bytes())
    report = json.loads((summary / "report.json").read_bytes())
    index = json.loads((folder / "indexed.json").read_bytes())
    who, details = review.audit_export(folder, extension=tier)
    if not (
        who == index["id"] == sid
        and checked["revision"] == source["recipe"]
        and source["manifest"] == PIN
        and checked["role"] == source["role"] == row["geometry_role"] == "fit"
        and report["capture"]["sha256"] == index["sha256"] == source["sha256"]
        and report["capture"]["bytes"] == source["bytes"] == row["listed_bytes"]
        and checked["stability_sha256"] == digest(summary / "stability.npz")
        and details == json.loads((folder / "audit.json").read_bytes())
        and max(details["moment9_relative_rms"].values()) < 1e-5
        and max(details["midplane_relative_rmse"].values()) < 1e-3
        and all(np.isfinite(v) for v in details["max_dg_rms_over_peak"].values())
    ):
        raise ValueError("Evidence, reconstruction or identity mismatch")
    with (
        np.load(summary / "stability.npz", allow_pickle=False) as full,
        np.load(summary / "reference.npz", allow_pickle=False) as ref,
    ):
        if len(full["frame"]) != details["clocks"]["core"]["count"] or str(full["id"]) != sid:
            raise ValueError("Stability support")
        for k in (
            "frame",
            "time_s",
            "ne",
            "ni",
            "Te",
            "Ti",
            "Gammae",
            "Gammai",
            "phi",
            "moment9",
            "velocity",
        ):
            if not np.array_equal(full[k][-200:], ref[k]):
                raise ValueError("Mismatched reference window: " + k)
    return details
