"""One-shot private CPU checks as each matched three-seed cohort returns. No mail or deployment."""

import os
import subprocess
import sys
import time
from pathlib import Path

import cd_screen as s
import m_fit
import scw_cd3 as controller
from filelock import FileLock

from tokop.cli.budget import atomic_json
from tokop.data.source import digest

SCRIPTS = [Path(f"scripts/cd_{name}.py") for name in ("scores", "reconstruction")]
ORDER = s.cp.cd.ORDER


def required(step):
    if step == "preview":
        return {f"{arm}2.0-{seed}" for arm in "CD" for seed in s.SEEDS[:2]}
    stages = ORDER[: ORDER.index(step) + 1]
    return {f"{arm}2.{k}-{seed}" for arm in "CD" for k in stages for seed in s.SEEDS}


def verify_outputs(step, sha):
    preview = step == "preview"
    name = "preview" if preview else f"through-{step}"
    files = [s.BASE / f"scores-{name}.json"]
    forecast = s.b.read(files[0])
    seeds = list(s.SEEDS[:2] if preview else s.SEEDS)
    stages = [0] if preview else list(ORDER[: ORDER.index(step) + 1])
    if (
        forecast["plan_sha256"] != sha
        or forecast["seeds"] != seeds
        or forecast["stages"] != stages
        or set(forecast["models"]) != {"C1", "D1", *(k.split("-")[0] for k in required(step))}
        or len(forecast["paired"]["report"]) != 4 * len(stages)
    ):
        raise ValueError("Unexpected matched grid")
    if not preview:
        files.append(s.BASE / f"reconstruction-{name}.json")
        aux = s.b.read(files[-1])
        if aux["plan_sha256"] != sha or aux["seeds"] != seeds or aux["stages"] != stages:
            raise ValueError("Reconstruction mismatch")
        for model, row in forecast["models"].items():
            if row["auxiliary_sha256"] != [aux["auxiliary_sha256"][f"{model}-{i}"] for i in seeds]:
                raise ValueError("Changed panel hashes")
    return {p.name: digest(p) for p in files}


def run():
    doc = controller.document()
    if doc != s.b.read(s.PLAN):
        raise ValueError("Changed plan")
    sha = digest(s.PLAN)
    code = {str(k): digest(k) for k in SCRIPTS}
    paths = {
        key: s.BASE / f"train{n}" / "campaign" / key
        for n, keys in doc["plan"]["shards"].items()
        for key in keys
    }

    def check():
        if digest(s.PLAN) != sha or any(digest(Path(k)) != v for k, v in code.items()):
            raise ValueError("Review inputs changed")
        leases = s.b.read(controller.BOOK)
        now = time.time()
        if now > max(v["start"] + v["reserved"] for v in leases.values()) + 5400:
            raise TimeoutError("Review deadline")
        if (
            all("elapsed" in row for row in leases.values())
            and not (s.BASE / "complete").exists()
            and now - controller.BOOK.stat().st_mtime > 240
        ):
            raise RuntimeError("Review incomplete assignments")

    for step in ("preview", *ORDER):
        dest = s.BASE / f"verified-{step}.ready"
        if dest.exists():
            if s.b.read(dest) != {"plan": sha, "scripts": code, "aggregates": verify_outputs(step, sha)}:
                raise ValueError("Earlier review changed")
            continue
        keys = required(step)
        print(time.ctime(), "Waiting through", step, len(keys), "fits", flush=True)
        while True:
            check()
            if (step != ORDER[-1] or (s.BASE / "complete").exists()) and all(
                (paths[key] / k).is_file() for key in keys for k in ("scores.json", *m_fit.OUTPUTS)
            ):
                break
            time.sleep(45)
        for script in SCRIPTS[:1] if step == "preview" else SCRIPTS:
            check()
            args = ["--preview"] if step == "preview" else ["--through", str(step)]
            print(time.ctime(), "Scoring", step, script, flush=True)
            subprocess.run([sys.executable, "-u", str(script), *args], check=True, timeout=5400)
        atomic_json(dest, {"plan": sha, "scripts": code, "aggregates": verify_outputs(step, sha)})
        print(time.ctime(), "Ready for review", step, flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    with FileLock(s.BASE / "review.lock", timeout=0):
        run()
