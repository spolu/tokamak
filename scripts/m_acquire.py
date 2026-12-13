"""M-0, on the first M node. Direct downloads overlap verified import of completed shots."""

import json
import os
import time
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path
from queue import SimpleQueue
from zipfile import ZipFile

import m_data as m
import m_payload
import m_zero
import numpy as np
import requests
from filelock import FileLock
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from tokop.cli.budget import atomic_json
from tokop.data import source
from tokop.data.source import digest, upstream

ROOT = m.PRIVATE / "acquisition"
CAMPAIGN = ROOT / "campaign"


def read(path):
    return json.loads(path.read_text())


def log(*args):
    print(time.strftime("%FT%T%z"), *args, flush=True)


def validate_seed(seed, manifest):
    allowed = set(map(str, manifest["train"]))
    if (
        not set(seed["hashes"]) <= allowed
        or seed["manifest_sha256"] != digest(m.DATA / "manifest.json")
        or len(seed["hashes"]) != len(seed["sizes"])
        or seed["sizes"].keys() != seed["hashes"].keys()
    ):
        raise ValueError("Bootstrap must contain only known train shots")
    for cohort in ("development", "audit"):
        prior = read(m.PRIVATE / f"sources-{cohort}.json")
        if not prior["hashes"].items() <= seed["hashes"].items():
            raise ValueError("Missing or changed M-0 inputs")
    return [sid for sid in manifest["train"] if str(sid) not in seed["hashes"]]


def observe_retries(events):
    # Same per-thread session and backoff as source.read_remote. Include recovered HTTP failures.
    class CountedRetry(Retry):
        def increment(self, method=None, url=None, response=None, *args, **kwargs):
            events.put(str(response.status) if response is not None else "network")
            return super().increment(method, url, response, *args, **kwargs)

    session = requests.Session()
    policy = CountedRetry(total=3, backoff_factor=0.5, status_forcelist=(429, 500, 502, 503, 504))
    session.mount("https://", HTTPAdapter(max_retries=policy))
    source._local.session = session


def tune(workers, rate, previous, retries, ceiling):
    if retries:
        workers = max(8, workers // 2)
        return workers, workers
    if previous and rate < 1.15 * previous:
        # Keep the cheaper setting if doubling concurrency brought little benefit.
        workers = max(8, workers // 2)
        return workers, workers
    return min(ceiling, 2 * workers), ceiling


def sparse_chunk(sid, key, part, array):
    """Retry a missing object. Zarr v2 gives absent chunks their declared fill, not zero."""
    try:
        return m.read_remote(sid, part), False
    except requests.HTTPError as error:
        response = error.response
        if (
            response is None
            or response.status_code != 404
            or response.url != f"{source.REMOTE}/{sid}.zarr/{part}"
            or key not in m.EQUILIBRIUM
            or array["fill_value"] != "NaN"
            or json.loads(m.read_remote(sid, key + "/.zarray")) != array
        ):
            raise
        # The pinned streaming reader closes its HTTPError before we can read the S3 error.
        with requests.get(response.url, timeout=(4, 30), stream=True, allow_redirects=False) as probe:
            if probe.status_code != 404 or b"<Code>NoSuchKey</Code>" not in probe.raw.read(1024):
                raise
    m.validate(key, array)
    block = np.full(array["chunks"], np.nan, dtype=array["dtype"])
    return m.Blosc(**{k: v for k, v in array["compressor"].items() if k != "id"}).encode(block), True


def fetch(sid, limit):
    try:
        return m.fetch(sid, limit)
    except requests.HTTPError as error:
        if error.response is None or error.response.status_code != 404:
            raise
        tmp = m.CACHE / f"{sid}.tmp"
        if not tmp.is_file() or error.response.url.endswith("/.zmetadata"):
            raise
    # m.fetch closed the partial ZIP. Complete only its missing, allowlisted chunks.
    absent = []
    with ZipFile(tmp, "a") as out:
        meta = json.loads(out.read("meta.json"))
        for key, (array, _) in meta.items():
            for part, _ in m.chunks(key, array):
                if part in out.NameToInfo:
                    continue
                blob, filled = sparse_chunk(sid, key, part, array)
                if filled:
                    absent.append(part)
                limit.reserve(len(blob))
                out.writestr(part, blob)
        if absent:
            out.writestr("sparse.json", json.dumps(absent))
            log("Verified Zarr NaN fill", sid, absent)
    dest = tmp.with_suffix(".zip")
    tmp.replace(dest)
    return digest(dest)


def prefetch(todo, seed, *, stage="train", ceiling=64):
    limit = m.Limit()
    already = {p.stem for p in m.CACHE.glob("*.zip")}
    limit.reserve(sum(n for k, n in seed["sizes"].items() if k not in already))
    missing = [sid for sid in todo if str(sid) not in already]
    log(stage, "to download", len(missing), "already cached", len(todo) - len(missing))
    if not missing:
        return ceiling
    workers = min(16, ceiling)
    events = SimpleQueue()
    previous = None
    finished = failures = sample = 0
    start = time.monotonic()
    with ThreadPoolExecutor(
        max_workers=ceiling, initializer=observe_retries, initargs=(events,)
    ) as pool:
        pending = {}
        while finished < len(missing):
            while len(pending) < workers and finished + len(pending) < len(missing):
                sid = missing[finished + len(pending)]
                pending[pool.submit(fetch, sid, limit)] = sid
            done, _ = wait(pending, return_when=FIRST_COMPLETED)
            retries = Counter()
            while not events.empty():
                retries[events.get()] += 1
            for job in done:
                sid = pending.pop(job)
                try:
                    job.result()
                except OSError as exc:
                    log("Transient failure", sid, str(exc)[:160])
                    failures += 1
                    retries["failed"] += 1
                    if failures >= 8:
                        raise
            finished += len(done)
            sample += len(done)
            if sample >= workers * 8 or retries or finished == len(missing):
                elapsed = time.monotonic() - start
                rate = 60 * sample / elapsed
                log(
                    stage,
                    finished,
                    "of",
                    len(missing),
                    "workers",
                    workers,
                    "shots/min",
                    round(rate, 1),
                    "HTTP retries",
                    dict(retries),
                    "failed",
                    failures,
                )
                if finished == len(missing):
                    break
                new, ceiling = tune(workers, rate, previous, retries, ceiling)
                previous = rate if new > workers else None
                if workers != new:
                    log("Adjusting concurrency", workers, "->", new)
                workers = new
                start = time.monotonic()
                sample = 0
    return workers


def wait_for_import(seed):
    deadline = time.monotonic() + 1200
    while not (ROOT / "import.ready").exists():
        if time.monotonic() >= deadline:
            raise TimeoutError("Missing controller handoff")
        log("Waiting for verified archive upload")
        time.sleep(20)
    for k, sha in seed["hashes"].items():
        path = m.CACHE / f"{k}.zip"
        if path.is_symlink() or path.stat().st_size != seed["sizes"][k] or digest(path) != sha:
            raise ValueError("Bad imported archive")
    log("All imported archives verified")


def check_gate():
    prior = read(m.PUBLIC / "M-0-audit.json")
    actual = read(m.PUBLIC / "M-0-training.json")
    if (
        not prior["passed"]
        or not actual["passed"]
        or actual["checks"] != prior["checks"]
        or actual["shots"] != 5541
        or actual["source_sha256"] != digest(m.PRIVATE / "sources-train.json")
    ):
        raise ValueError("Review M-0 gate before opening validation")
    atomic_json(CAMPAIGN / "training.json", actual)


def assemble(stage):
    root = m.PRIVATE / "payload" / stage
    summary = root / "summary.json"
    if not summary.exists():
        if root.exists() and list(root.glob("*.npz")):
            raise ValueError("Review partial payload before resuming")
        m_payload.run(stage)
    info = read(summary)
    if info["stage"] != stage or info["code_sha256"] != digest(Path(m_payload.__file__)):
        raise ValueError("Wrong payload")
    files = {k + ".npz": v["sha256"] for k, v in info["splits"].items()}
    if stage == "train":
        files["stats.npz"] = info["stats_sha256"]
    if any(digest(root / name) != sha for name, sha in files.items()):
        raise ValueError("Bad payload checksum")
    atomic_json(CAMPAIGN / (stage + "-payload.json"), info)


def run():
    log("Checking pinned upstream")
    upstream(fetch=True)
    seed = read(ROOT / "seed.json")
    manifest = m.manifest()
    todo = validate_seed(seed, manifest)
    with FileLock(m.PRIVATE / "fetch.lock", timeout=0):
        workers = prefetch(todo, seed)
        wait_for_import(seed)
        if not (m.PRIVATE / "sources-train.json").exists():
            m.run("train")
    log("Validating remaining 5541 training shots")
    if not (m.PUBLIC / "M-0-training.json").exists():
        m_zero.run("train")
    check_gate()
    log("Training support passed. Starting validation acquisition.")
    with FileLock(m.PRIVATE / "fetch.lock", timeout=0):
        if not (m.PRIVATE / "sources-validation.json").exists():
            prefetch(m.members(manifest, "validation"), seed, stage="validation", ceiling=workers)
            m.run("validation")
    log("Building payloads")
    with FileLock(m.PRIVATE / "payload.lock", timeout=0):
        for stage in ("train", "validation"):
            assemble(stage)
    log("M-0 verified; raw archives retained on this node only for the newly downloaded shots")
    print("Campaign complete", flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    for path in (CAMPAIGN, m.CACHE):
        path.mkdir(parents=True, exist_ok=True)
    with FileLock(ROOT / "stage.lock", timeout=0):
        run()
