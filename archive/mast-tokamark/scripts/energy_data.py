"""Experiment 5. Private, bounded pilot: the first 100 flagged *training* shots, no substitutes."""

import json
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from itertools import product
from math import prod
from pathlib import Path

import numpy as np
import pandas as pd
from filelock import FileLock
from numcodecs import get_codec

from tokop.cli.budget import atomic_json
from tokop.data.full import DATA, REPORT
from tokop.data.source import RAW, UPSTREAM, digest, read_remote, store_digest, upstream

CACHE = Path(".cache/MAST-energy")
PRIVATE = Path("artifacts/runs/next")
PUBLIC = Path("artifacts/next")
CATALOG = UPSTREAM / "src/MAST_tools/metadata/signal_availability.csv"
FLAGS = (
    "equilibrium-whmd",
    "equilibrium-psi",
    "thomson_scattering-p_e",
    "summary-power_nbi",
    "summary-power_radiated",
    "summary-ip",
    "equilibrium-vloop_static",
    "equilibrium-vloop_dynamic",
    "charge_exchange-t_i",
)
GROUPS = {
    "equilibrium": "time psi major_radius z magnetic_axis_r magnetic_axis_z lcfs_r lcfs_z rpsi100_in rpsi100_out rpsi95_in rpsi95_out rpsi90_in rpsi90_out whmd vloop_static vloop_dynamic li elongation minor_radius",
    "thomson_scattering": "time major_radius t_e n_e p_e",
    "summary": "time ip power_nbi power_radiated",
    "charge_exchange": "time major_radius t_i",
}
KEYS = [g + "/" + key for g, v in GROUPS.items() for key in v.split()]


def cohort():
    upstream()
    audit = json.loads((REPORT / "audit.json").read_text())
    path = DATA / "manifest.json"
    if digest(path) != audit["manifest_sha256"]:
        raise ValueError("Membership changed")
    m = json.loads(path.read_text())
    if digest(CATALOG) != "58efcdef6364a70fd3866cb55b02274b3920ffda312efcbc4f3c83b181b53431":
        raise ValueError("Changed catalogue")
    table = pd.read_csv(CATALOG).set_index("shot_id")
    flagged = table.reindex(m["train"])[list(FLAGS)].eq(True).all(axis=1)
    ids = flagged.index[flagged].tolist()
    if (
        not table.index.is_unique
        or len(ids) != 1248
        or set(ids) & set(m["val"])
        or not set(ids) <= set(m["train"])
    ):
        raise ValueError("Changed catalogue cohort")
    return ids[:100], m


def validate(meta):
    if (
        meta["zarr_format"] != 2
        or meta["filters"]
        or meta["compressor"]["id"] != "blosc"
        or meta["order"] != "C"
        or meta["dtype"] not in ("<f4", "<f8")
        or not 1 <= len(meta["shape"]) <= 3
        or len(meta["chunks"]) != len(meta["shape"])
        or min(*meta["shape"], *meta["chunks"]) < 1
        or max(meta["shape"]) > 20000
        or prod(meta["shape"]) > 4_000_000
        or prod(meta["chunks"]) > 1_000_000
    ):
        raise ValueError(f"Unexpected array {meta}")


def array(base, key, meta):
    validate(meta)
    shape = meta["shape"]
    chunks = meta["chunks"]
    codec = get_codec(meta["compressor"])
    data = np.empty(shape, dtype=meta["dtype"])
    for idx in product(*(range(0, s, c) for s, c in zip(shape, chunks, strict=True))):
        suffix = ".".join(str(i // c) for i, c in zip(idx, chunks, strict=True))
        part = base / key / suffix
        if not part.exists():
            if base.parent != CACHE:
                raise ValueError("Missing original benchmark chunk")
            blob = read_remote(int(base.name.split(".")[0]), key + "/" + suffix)
            part.parent.mkdir(parents=True, exist_ok=True)
            tmp = part.with_suffix(".downloading")
            tmp.write_bytes(blob)
            tmp.replace(part)
        raw = np.frombuffer(codec.decode(part.read_bytes()), dtype=data.dtype).reshape(chunks)
        ix = tuple(slice(i, i + c) for i, c in zip(idx, chunks, strict=True))
        data[ix] = raw[tuple(slice(n) for n in data[ix].shape)]
    return data


def prepare(sid, original):
    dest = CACHE / f"{sid}.npz"
    raw = RAW / f"{sid}.zarr"
    if store_digest(raw) != original:
        raise ValueError(f"Changed original store: {sid}")
    if dest.exists():
        return digest(dest)
    tmp = CACHE / f"{sid}.partial"
    tmp.mkdir(parents=True, exist_ok=True)
    metadata = tmp / ".zmetadata"
    if not metadata.exists():
        pending = tmp / "metadata.downloading"
        pending.write_bytes(read_remote(sid, ".zmetadata"))
        pending.replace(metadata)
    meta = json.loads(metadata.read_text())["metadata"]
    subset = {}
    attrs = {}
    for key in KEYS:
        if key + "/.zarray" not in meta:
            continue
        spec = meta[key + "/.zarray"]
        base = tmp
        local = raw / key / ".zarray"
        if local.exists():
            if json.loads(local.read_text()) != spec:
                raise ValueError(f"{sid}: changed grid")
            base = raw
        subset[key] = array(base, key, spec)
        attrs[key] = meta[key + "/.zattrs"]
    if store_digest(raw) != original:
        raise ValueError("Unexpected change to primary store")
    partial = tmp / "extra.npz"
    np.savez_compressed(
        partial, attrs=json.dumps(attrs, sort_keys=True), metadata_sha256=digest(metadata), **subset
    )
    partial.replace(dest)
    return digest(dest)


def load(sid):
    with np.load(CACHE / f"{sid}.npz", allow_pickle=False) as data:
        return {k: data[k] for k in KEYS if k in data}, json.loads(str(data["attrs"]))


def run():
    ids, m = cohort()
    print("Energy cohort: 20 development then 80 audit; 1248 flagged train candidates", flush=True)
    hashes = {}
    failures = {}
    if len(set(ids)) != 100:
        raise ValueError("Expected 100 distinct shots")
    for split in (ids[:20], ids[20:]):
        with ThreadPoolExecutor(max_workers=8) as pool:
            jobs = {pool.submit(prepare, sid, m["store_sha256"][str(sid)]): sid for sid in split}
            for job in as_completed(jobs):
                sid = jobs[job]
                try:
                    hashes[str(sid)] = job.result()
                except (OSError, ValueError, RuntimeError, KeyError) as exc:
                    failures[str(sid)] = str(exc)
                    print("Failed", sid, str(exc), flush=True)
                if (len(hashes) + len(failures)) % 5 == 0:
                    print("Prepared", len(hashes), "failed", len(failures), flush=True)
    manifest = {
        "train_only": True,
        "ids": ids,
        "catalog_sha256": digest(CATALOG),
        "source_manifest": digest(DATA / "manifest.json"),
        "sha256": hashes,
        "failures": failures,
    }
    path = PRIVATE / "energy-index.json"
    if path.exists():
        old = json.loads(path.read_text())
        if any(hashes.get(k) != v for k, v in old["sha256"].items()):
            raise ValueError("Changed cached energy shot")
    atomic_json(path, manifest)
    if failures:
        raise RuntimeError("Incomplete download; retry same cohort")
    print("All 100 stores verified", flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    CACHE.mkdir(parents=True, exist_ok=True)
    PRIVATE.mkdir(parents=True, exist_ok=True)
    with FileLock(PRIVATE / "energy.lock", timeout=0):
        run()
