"""M-0, on the first M node. Direct downloads overlap verified import of completed shots."""

import json
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import m_data as m
import m_payload
import m_zero
from filelock import FileLock

from tokop.cli.budget import atomic_json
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


def prefetch(todo, seed):
    limit = m.Limit()
    already = {p.stem for p in m.CACHE.glob("*.zip")}
    limit.reserve(sum(n for k, n in seed["sizes"].items() if k not in already))
    log(
        "Direct training acquisition", len(todo), "to check;", len(seed["hashes"]), "imported separately"
    )
    successful = failures = 0
    start = time.monotonic()
    with ThreadPoolExecutor(max_workers=8) as pool:
        jobs = {pool.submit(m.fetch, sid, limit): sid for sid in todo}
        for job in as_completed(jobs):
            try:
                job.result()
                successful += 1
            except OSError as exc:
                log("Transient failure", jobs[job], str(exc)[:160])
                failures += 1
                if failures >= 8:
                    for pending in jobs:
                        pending.cancel()
                    raise
            if successful in (1, 10) or (successful + failures) % 50 == 0:
                log(
                    "Training cache",
                    successful,
                    "retries pending",
                    failures,
                    "elapsed",
                    round(time.monotonic() - start, 1),
                    "s",
                )
    return failures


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
        prefetch(todo, seed)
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
