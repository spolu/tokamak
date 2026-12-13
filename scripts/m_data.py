"""M-0. Fetch only the magnetic observations and equilibrium labels from allowed task-3-1 shots."""

import argparse
import json
import os
import shutil
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from itertools import product
from math import prod
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import yaml
from energy_data import CACHE as ENERGY
from filelock import FileLock
from numcodecs import Blosc

from tokop.cli.budget import atomic_json
from tokop.data.full import DATA, REPORT
from tokop.data.source import RAW, UPSTREAM, digest, read_remote, upstream

CACHE = Path(".cache/MAST-M1")
PRIVATE = Path("artifacts/runs/m")
PUBLIC = Path("artifacts/m")
TASK = UPSTREAM / "src/tokamark/tasks_configs/group_1_reconstruction/task_1-3.yaml"
FIELDS = (
    "magnetics/flux_loop_flux",
    "magnetics/b_field_pol_probe_ccbv_field",
    "magnetics/b_field_pol_probe_obr_field",
    "magnetics/b_field_pol_probe_obv_field",
    "magnetics/b_field_tor_probe_saddle_voltage",
    "pf_active/coil_current",
    "pf_active/solenoid_current",
    "summary/ip",
)
CLOCKS = ("magnetics/time", "magnetics/time_saddle", "pf_active/time", "summary/time")
CHANNELS = (
    "magnetics/flux_loop_channel",
    "magnetics/b_field_pol_probe_ccbv_channel",
    "magnetics/b_field_pol_probe_obr_channel",
    "magnetics/b_field_pol_probe_obv_channel",
    "magnetics/b_field_tor_probe_saddle_voltage_channel",
    "pf_active/current_channel",
)
EQUILIBRIUM = tuple(
    "equilibrium/" + name
    for name in [
        "time",
        "psi",
        "major_radius",
        "z",
        "magnetic_axis_r",
        "magnetic_axis_z",
        "lcfs_r",
        "lcfs_z",
        "rpsi90_in",
        "rpsi90_out",
        "rpsi95_in",
        "rpsi95_out",
        "rpsi100_in",
        "rpsi100_out",
    ]
)
KEYS = (*FIELDS, *CLOCKS, *CHANNELS, *EQUILIBRIUM)
STAGES = ("development", "audit", "train", "validation")


def manifest():
    upstream()
    audit = json.loads((REPORT / "audit.json").read_text())
    path = DATA / "manifest.json"
    if digest(path) != audit["manifest_sha256"]:
        raise ValueError("Wrong task membership")
    m = json.loads(path.read_text())
    if len(set(m["train"])) != 5641 or len(set(m["val"])) != 1357 or set(m["train"]) & set(m["val"]):
        raise ValueError("Wrong splits")
    task = yaml.safe_load(TASK.read_text())["sources_and_signals"]
    if tuple("/".join(pair) for pair in task["input_name"]) != FIELDS:
        raise ValueError("Unexpected magnetic task")
    return m


def members(m, stage):
    if stage == "development":
        return m["train"][:20]
    if stage == "audit":
        return m["train"][20:100]
    if stage == "train":
        return m["train"]
    if stage == "validation":
        return m["val"]
    raise ValueError(stage)


def validate(key, a):
    dtype = np.dtype(a["dtype"])
    shape, chunks = a["shape"], a["chunks"]
    if (
        key not in KEYS
        or a["zarr_format"] != 2
        or a["filters"]
        or a["order"] != "C"
        or a["compressor"]["id"] != "blosc"
        or not 1 <= len(shape) <= 3
        or len(shape) != len(chunks)
        or min(*shape, *chunks) <= 0
        or max(shape) > 100000
        or prod(shape) * dtype.itemsize > 48_000_000
        or prod(chunks) * dtype.itemsize > 8_000_000
        or not (
            (key in CHANNELS and dtype.kind == "U" and dtype.itemsize <= 512)
            or (key not in CHANNELS and a["dtype"] in ("<f4", "<f8"))
        )
    ):
        raise ValueError(f"Unexpected array {key}: {a}")


def chunks(key, a):
    validate(key, a)
    sizes = a["chunks"]
    for start in product(*(range(0, n, s) for n, s in zip(a["shape"], sizes, strict=True))):
        suffix = ".".join(str(i // s) for i, s in zip(start, sizes, strict=True))
        ix = tuple(slice(i, min(i + s, n)) for i, s, n in zip(start, sizes, a["shape"], strict=True))
        yield key + "/" + suffix, ix


def load(sid):
    arrays, attrs = {}, {}
    with ZipFile(CACHE / f"{sid}.zip") as z:
        meta = json.loads(z.read("meta.json"))
        for key in meta:
            a, attrs[key] = meta[key]
            validate(key, a)
            x = np.empty(a["shape"], dtype=a["dtype"])
            for part, ix in chunks(key, a):
                data = z.read(part)
                if int.from_bytes(data[4:8], "little") != prod(a["chunks"]) * x.dtype.itemsize:
                    raise ValueError("Wrong chunk length")
                block = np.frombuffer(Blosc().decode(data), dtype=x.dtype).reshape(a["chunks"])
                x[ix] = block[tuple(slice(n) for n in x[ix].shape)]
            arrays[key] = x
    return arrays, attrs


class Limit:
    def __init__(self):
        self.lock = threading.Lock()
        used = sum(p.stat().st_size for p in CACHE.iterdir() if p.is_file())
        self.remaining = min(45_000_000_000 - used, shutil.disk_usage(CACHE).free - 25_000_000_000)

    def reserve(self, n):
        with self.lock:
            if self.remaining < n:
                raise RuntimeError("M-0 cache limit reached")
            self.remaining -= n


def fetch(sid, limit):
    dest = CACHE / f"{sid}.zip"
    if dest.exists():
        return digest(dest)
    old = ENERGY / f"{sid}.partial"
    md = old / ".zmetadata"
    meta = json.loads(md.read_bytes() if md.is_file() else read_remote(sid, ".zmetadata"))["metadata"]
    subset = {
        key: (meta[key + "/.zarray"], meta[key + "/.zattrs"]) for key in KEYS if key + "/.zarray" in meta
    }
    tmp = dest.with_suffix(".tmp")
    with ZipFile(tmp, "w") as out:
        limit.reserve(65536)
        out.writestr("meta.json", json.dumps(subset, sort_keys=True))
        for key, (a, _) in subset.items():
            for part, _ in chunks(key, a):
                # The two original caches are read-only.
                source = old / part if key != "summary/time" else RAW / f"{sid}.zarr" / part
                blob = source.read_bytes() if source.is_file() else read_remote(sid, part)
                limit.reserve(len(blob))
                out.writestr(part, blob)
    tmp.replace(dest)
    return digest(dest)


def run(stage):
    m = manifest()
    if stage == "validation" and not (PUBLIC / "M-0-training.json").exists():
        raise ValueError("Freeze the training-only audit before validation")
    ids = members(m, stage)
    limit = Limit()
    existing = {}
    for path in PRIVATE.glob("sources-*.json"):
        previous = json.loads(path.read_text())
        for sid, sha in previous["hashes"].items():
            if existing.setdefault(sid, sha) != sha:
                raise ValueError("Conflicting prior hashes")
    hashes, failed = {}, []
    print("M-0", stage, len(ids), "shots", len(KEYS), "allowlisted arrays at most", flush=True)
    with ThreadPoolExecutor(max_workers=8) as pool:
        jobs = {pool.submit(fetch, sid, limit): str(sid) for sid in ids}
        for job in as_completed(jobs):
            sid = jobs[job]
            try:
                sha = job.result()
                if sid in existing and sha != existing[sid]:
                    raise RuntimeError("Archive changed")
                hashes[sid] = sha
            except (OSError, ValueError, RuntimeError, KeyError) as exc:
                print("Failed", sid, str(exc)[:240], flush=True)
                failed.append(sid)
            if (len(hashes) + len(failed)) % (10 if len(ids) <= 100 else 100) == 0:
                print(stage, len(hashes), "cached", len(failed), "failed", flush=True)
            if len(failed) >= 8:
                for future in jobs:
                    future.cancel()
                raise RuntimeError("Repeated acquisition failures; inspect before retry")
    if failed:
        raise RuntimeError(f"Retry the same cohort: {len(failed)} failures")
    atomic_json(
        PRIVATE / f"sources-{stage}.json",
        {
            "manifest_sha256": digest(DATA / "manifest.json"),
            "task_sha256": digest(TASK),
            "hashes": dict(sorted(hashes.items())),
            "bytes": sum((CACHE / f"{sid}.zip").stat().st_size for sid in ids),
        },
    )
    print(stage, "verified", len(hashes), "archives", flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=STAGES)
    args = parser.parse_args()
    for path in (CACHE, PRIVATE):
        path.mkdir(parents=True, exist_ok=True)
    with FileLock(PRIVATE / "fetch.lock", timeout=0):
        run(args.stage)
