"""Deploy one information screen after the previous host lease has ended. No chained starts."""

import argparse
import io
import json
import os
import shlex
import signal
import subprocess
import sys
import tarfile
import time
from pathlib import Path

import screen_gpu as screen
import scw_followup as follow
import scw_h100 as cloud
import scw_peer as peer
from filelock import FileLock

from tokop.cli.budget import PER_FIT, TOTAL
from tokop.data.source import digest

PRIOR = Path("artifacts/runs/followup")
PREVIOUS = {"actuator": ("past", peer.WORK), "memory": ("A", "/srv/tokop/tokop-h100")}


def package(stage):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as archive:
        for name, value in screen.software(stage).items():
            path = Path(name)
            if path.is_symlink() or not path.is_file() or digest(path) != value:
                raise ValueError(f"Bad screen file {name}")
            archive.add(path, recursive=False)
    return buf.getvalue()


def histories(stage):
    if stage == "actuator":
        return []
    meta = json.loads(screen.info.AUDIT.read_text())
    paths = []
    for name in ("train", "selection", "report", "isolated", "sustained"):
        path = screen.info.HISTORY / f"{name}.npz"
        if path.is_symlink() or digest(path) != meta["splits"][name]["sha256"]:
            raise ValueError("Unverified history")
        paths.append(str(path))
    return paths


def deploy(conn, stage, archive, files):
    work = "/srv/tokop/screen-" + stage
    runs = screen.BASE / stage
    old = PREVIOUS[stage][1]
    unit = "tokop-screen-" + stage
    shell = f"""set -eu
test -x {old}/.venv/bin/python
test -f {old}/artifacts/runs/full/data/manifest.json
install -d -o tokop -g tokop -m 700 {work}
cd {work}
test ! -f {runs}/complete
test "$(df -B1 --output=avail . | tail -1)" -gt 22000000000
runuser -u tokop -- tar xf - --no-same-owner
install -d -o tokop -g tokop -m 700 artifacts/runs/full {runs}
test -L artifacts/runs/full/data || ln -s {old}/artifacts/runs/full/data artifacts/runs/full/data
df -h .
"""
    subprocess.run([*conn, shell], check=True, input=archive, timeout=90)
    if files:
        dest = work + "/" + str(screen.info.HISTORY)
        subprocess.run([*conn, f"install -d -o tokop -g tokop -m 700 {dest}"], check=True, timeout=60)
        subprocess.run(
            [
                "rsync",
                "-rt",
                "--checksum",
                "-e",
                shlex.join(conn[:-1]),
                *files,
                conn[-1] + ":" + dest + "/",
            ],
            check=True,
            timeout=480,
        )
        subprocess.run([*conn, f"chown tokop:tokop {dest}/*.npz"], check=True, timeout=60)
    cmd = f"""set -eu
cd {work}
systemd-run --unit={unit} --remain-after-exit --uid=tokop --working-directory={work} --setenv=HOME=/srv/tokop --setenv=PYTHONPATH={work}/src --property=UMask=0077 --property=RuntimeMaxSec={TOTAL} /bin/bash -c 'set -eo pipefail; {old}/.venv/bin/python -u scripts/screen_gpu.py {stage} 2>&1 | tee -a {runs}/campaign.log; touch {runs}/complete'
"""
    subprocess.run([*conn, cmd], check=True, timeout=60)
    cloud.WORK, cloud.RUNS, cloud.MIRROR, cloud.UNIT = work, str(runs), runs.resolve(), unit


def preflight(stage):
    root = screen.BASE / stage
    source, _ = PREVIOUS[stage]
    if not (PRIOR / f"{source}.ready").is_file():
        raise ValueError(f"Wait for {source} verification")
    if stage == "actuator" and not all(
        (PRIOR / "peer/campaign" / f).is_file() for f in ("probe.json", "probe-budget.json")
    ):
        raise ValueError("Wait for capacity probe retrieval")
    if (root / "complete").exists():
        raise FileExistsError("Already collected")
    plan, configs = screen.info.arms(stage)
    work = root / "campaign"
    prior = work / "campaign.json"
    if prior.exists():
        spec = json.loads(prior.read_text())
        if (
            spec["software"] != screen.software(stage)
            or spec["configs"] != configs
            or spec["stage"] != stage
            or spec["plan"] != plan
        ):
            raise ValueError("Changed inputs; preserve the prior run")
        if not (work / "budget.json").exists():
            raise ValueError("Missing prior accounting")
        used = json.loads((work / "budget.json").read_text())
        if sum(used.values()) >= TOTAL - 60 or any(
            s >= PER_FIT - 5 for k, s in used.items() if k != "setup"
        ):
            raise ValueError("Budget exhausted")
        if (root / "campaign.log").read_text().rstrip().endswith("Campaign complete"):
            raise ValueError("Remote completion seen; verify copies before any restart")
    elif work.exists():
        raise ValueError("Unknown previous screen")
    return package(stage), histories(stage)


def launch(node, stage):
    root = screen.BASE / stage
    archive, files = preflight(stage)
    cloud.start(node, False)
    try:
        server = cloud.inspect(node)
        conn = cloud.ssh(node, server)
        lease = {"pid": os.getpid(), "ip": cloud.address(server)["id"], "end": time.time() + TOTAL}
        (root / "lease.json").write_text(json.dumps(lease))
        with (root / "guard.log").open("a") as log:
            guard = subprocess.Popen(
                [sys.executable, "-u", __file__, stage, "guard"],
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                stdin=subprocess.DEVNULL,
            )
            (root / "guard.pid").write_text(f"{guard.pid}\n")
        print("Guarded lease; deploying", stage, flush=True)
        deploy(conn, stage, archive, files)
        if guard.poll() is not None:
            raise RuntimeError("Missing watchdog")
        cloud.watch(conn, hours=(lease["end"] - time.time()) / 3600)
    finally:
        cloud.release(node)
    # Verify additional hashes locally after releasing compute.
    plan, configs = screen.info.arms(stage)
    for seed in plan["seeds"]:
        for name in configs:
            screen.verified(root / "campaign" / f"{name}-{seed}")
    (root / "complete").write_text(digest(root / "campaign/campaign.json") + "\n")
    print("All screen artifacts retrieved", flush=True)


def main(stage, action):
    root = screen.BASE / stage
    root.mkdir(exist_ok=True, parents=True)
    if stage == "actuator":
        node = peer.peer()
        cloud.LOCAL = peer.LOCAL
    else:
        node = json.loads((cloud.LOCAL / "node.json").read_text())
    cloud.WORK = PREVIOUS[stage][1]
    follow.RUNS = str(root)
    if action == "guard":
        follow.guard(node)
    else:

        def interrupt(sig, frame):
            raise SystemExit(128 + sig)

        signal.signal(signal.SIGTERM, interrupt)
        with FileLock(root / "controller.lock", timeout=0), (root / "monitor.log").open("a") as log:
            os.dup2(log.fileno(), 1)
            os.dup2(log.fileno(), 2)
            (root / "monitor.pid").write_text(f"{os.getpid()}\n")
            launch(node, stage)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=screen.STAGES)
    parser.add_argument("action", choices=("launch", "guard"))
    args = parser.parse_args()
    main(args.stage, args.action)
