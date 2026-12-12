"""Fetch only task 3-1 arrays from TokaMark's public v1 Zarr endpoint."""

import json
import shutil
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from hashlib import file_digest, sha256
from itertools import product
from pathlib import Path

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from tokop.data.windows import CONTROLS, PROFILES

UPSTREAM = Path(".cache/tokamark")
BENCHMARK = "807b6be7733d3a1653bfb76a3b592f7c8372ab15"
BASELINE = "1e7c489653716a60ffe0b4c2a6a2e51883228695"
HF_REV = "5de1dd5c72266b190f9e170cb8453c1b46386863"
DATASET = "UKAEA-IBM-STFC/tokamark-v1"
REMOTE = "https://s3.echo.stfc.ac.uk/mast/tokamark/v1"
RAW = Path(".cache/MAST-v1")
DATA = Path("artifacts/mast")
STATS_FILE = "artifacts/shots_stats/shots_stats_all.csv"
FILES = (
    "src/tokamark/tasks_configs/group_3_profiles_dynamics/task_3-1.yaml",
    "src/tokamark/metadata/TokaMark_temporal_data_splits.csv",
    "src/tokamark/metadata/temporal_split_signals_stats.yaml",
    "src/tokamark/metadata/random_split_signals_stats.yaml",
    "src/MAST_tools/metadata/temporal_split_outlier_metadata.yaml",
    "src/MAST_tools/MAST_dataset.py",
    "src/tokamark/tools/TokaMark_dataset.py",
    "src/MAST_tools/utils/store_utils.py",
    "src/tokamark/data.py",
    "src/tokamark/tasks.py",
    "src/tokamark/data_split.py",
    "src/tokamark/evaluator.py",
    "scripts/persistence.py",
    STATS_FILE,
)


def digest(path):
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def upstream(fetch=False):
    git = ["git", "-C", str(UPSTREAM)]
    if not UPSTREAM.exists() and fetch:
        UPSTREAM.mkdir(parents=True)
        subprocess.run(git + ["init", "-q"], check=True)
        url = "https://github.com/UKAEA-IBM-STFC-Fusion-FMs/tokamark.git"
        subprocess.run(git + ["fetch", "--depth=1", url, BENCHMARK], check=True)
        subprocess.run(git + ["checkout", "-q", "--detach", BENCHMARK], check=True)
    if not UPSTREAM.exists():
        raise RuntimeError("Run audit first")
    if subprocess.check_output(git + ["rev-parse", "HEAD"], text=True).strip() != BENCHMARK:
        raise RuntimeError("Unexpected TokaMark revision")
    subprocess.run(git + ["diff", "--quiet", "HEAD"], check=True)
    sys.path[:0] = [str(UPSTREAM.resolve() / "src"), str(UPSTREAM.resolve())]


def inventory():
    url = f"https://huggingface.co/api/datasets/{DATASET}/tree/{HF_REV}"
    response = requests.get(url, timeout=30)
    response.raise_for_status()
    files = [r for r in response.json() if r["path"].endswith(".tar")]
    if len(files) != 58:
        raise RuntimeError("Incomplete v1 archive listing")
    return {
        "data_card": DATASET,
        "revision": HF_REV,
        "archive_bytes": sum(f["size"] for f in files),
        "batches": {f["path"]: f["size"] for f in files},
        "accessor": REMOTE,
        "benchmark": BENCHMARK,
        "reference_cnn_lstm": BASELINE,
        "licenses": {
            "TokaMark code": "OpenMDW-1.0",
            "HF release": "CC BY 4.0",
            "MAST group metadata": "includes CC BY-SA 4.0",
            "reference code": "empty LICENSE.md",
        },
        "sha256": {f: digest(UPSTREAM / f) for f in FILES},
    }


class CacheBudget:
    def __init__(self, limit_gb):
        if not 0 < limit_gb <= 50:
            raise ValueError("Cache limit must be in (0, 50] GB")
        self.used = sum(f.stat().st_size for f in RAW.rglob("*") if f.is_file())
        self.limit = min(int(limit_gb * 1e9), self.used + shutil.disk_usage(".").free - 1_000_000_000)
        self.lock = threading.Lock()
        self.reserve(0)

    def reserve(self, size):
        with self.lock:
            if self.used + size > self.limit:
                raise RuntimeError("Raw cache or disk budget exceeded; stopping")
            self.used += size


_local = threading.local()


def read_remote(shot, key):
    if not hasattr(_local, "session"):
        session = requests.Session()
        session.mount(
            "https://",
            HTTPAdapter(
                max_retries=Retry(
                    total=3, backoff_factor=0.5, status_forcelist=(429, 500, 502, 503, 504)
                )
            ),
        )
        _local.session = session
    with _local.session.get(f"{REMOTE}/{shot}.zarr/{key}", timeout=(4, 30), stream=True) as response:
        response.raise_for_status()
        size = int(response.headers["Content-Length"])
        if size > 8_000_000:
            raise RuntimeError("Unexpectedly large task chunk")
        blob = response.content
        if len(blob) != size:
            raise OSError("Truncated chunk")
        return blob


def store_digest(root):
    h = sha256()
    for path in sorted(root.rglob("*")):
        if path.is_file():
            h.update(str(path.relative_to(root)).encode())
            h.update(path.read_bytes())
    return h.hexdigest()


def fetch_shot(shot, budget):
    root = RAW / f"{shot}.zarr"
    if root.exists():
        return store_digest(root)
    temp = root.with_suffix(".partial")
    if temp.exists():
        shutil.rmtree(temp)
    arrays = {signal.replace("-", "/") for signal in PROFILES + CONTROLS}
    groups = {a.split("/")[0] for a in arrays}
    arrays |= {g + "/time" for g in groups} | {"thomson_scattering/major_radius"}
    metadata = json.loads(read_remote(shot, ".zmetadata"))
    keep = {f"{g}/.zgroup" for g in groups} | {f"{g}/.zattrs" for g in groups} | {".zgroup", ".zattrs"}
    keep |= {f"{a}/{suffix}" for a in arrays for suffix in [".zattrs", ".zarray"]}
    subset = metadata["metadata"] = {k: v for k, v in metadata["metadata"].items() if k in keep}

    def write(key, blob):
        budget.reserve(len(blob))
        file = temp / key
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_bytes(blob)

    write(".zmetadata", json.dumps(metadata, sort_keys=True).encode())
    for key, value in subset.items():
        write(key, json.dumps(value, sort_keys=True).encode())
        if key.endswith("/.zarray"):
            grid = [
                range((n + c - 1) // c) for n, c in zip(value["shape"], value["chunks"], strict=True)
            ]
            for index in product(*grid):
                chunk = key.removesuffix(".zarray") + ".".join(map(str, index))
                write(chunk, read_remote(shot, chunk))
    temp.rename(root)
    return store_digest(root)


def acquire(ids, limit):
    budget = CacheBudget(limit)
    print(f"Fetching {len(ids)} train/val stores, task arrays only", flush=True)
    with ThreadPoolExecutor(max_workers=8) as pool:
        hashes = {}
        for sid, value in zip(ids, pool.map(lambda s: fetch_shot(s, budget), ids), strict=True):
            hashes[sid] = value
            if len(hashes) % 100 == 0 or len(hashes) == len(ids):
                print(f"Cached {len(hashes)}/{len(ids)} stores, {budget.used / 1e6:.1f} MB", flush=True)
    # Pin the actual selected v1 objects, not just the archive inventory.
    for experiment in ("pilot", "validation100", "scale1000"):
        snapshot = Path("artifacts") / experiment / "manifest.json"
        if snapshot.exists():
            known = json.loads(snapshot.read_text())["store_sha256"]
            for sid, value in hashes.items():
                if str(sid) in known and known[str(sid)] != value:
                    raise RuntimeError(f"Store checksum differs from {experiment}: {sid}")
    return {"store_sha256": hashes, "cache_bytes": budget.used}
