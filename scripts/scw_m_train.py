"""M-1 controller: prepare available H100s, seal one matched comparison, run and release."""

import argparse
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import m_budget as budget
import m_distribute as transfer
import m_fit as fit
import m_profile as p
import m_shard as shard
import scw_h100 as cloud
import scw_m as stage
from filelock import FileLock

from tokop.cli.budget import atomic_json
from tokop.data.source import digest

ROOT = p.BASE / "training"
PLAN = ROOT / "plan.json"
PROFILE = p.ROOT / "profile.json"
CONFIG = p.ROOT / "campaign.json"
UNIT = "tokop-m-training"


def check():
    if PLAN.exists():
        raise FileExistsError("Training assignments already frozen")
    current = budget.ledger()
    if any("elapsed" not in row or row["keys"] for row in current["leases"]):
        raise RuntimeError("Review earlier reservation")
    if (p.ROOT.parent / "complete").read_text().strip() != digest(PROFILE) or p.b.read(CONFIG)[
        "software"
    ] != p.software():
        raise ValueError("Check profiling inputs")
    admission = p.b.read(p.PUBLIC / "M-1-admission.json")
    if admission["profile_sha256"] != digest(PROFILE):
        raise ValueError("Wrong admission")
    profile = p.b.read(PROFILE)
    for count in range(1, 5):
        a = shard.assignment(profile, budget.charged(current), count, 900)
        if len(a["review"]["estimates"]) != 20 or a["review"]["attempts"][-1]["epochs"] != 30:
            raise RuntimeError("Published comparison no longer fits")
    for index in range(1, 5):
        node = stage.identity(index)
        state = cloud.inspect(node)
        if (
            not state["protected"]
            or state["state"] not in ("stopped", "archived")
            or state["public_ips"]
        ):
            raise RuntimeError("Expected protected, released M node")
        if not (stage.LOCAL / f"m{index}" / "private-nic.json").exists():
            raise ValueError("Missing private network")
    transfer.bootstrap()
    print("Preflight passed; prior aggregate s", round(budget.charged(current), 1), flush=True)


def directory(run, index):
    return ROOT / run / f"m{index}"


def cmd(action, run, index):
    return [sys.executable, "-u", __file__, action, "--run", run, "--node", str(index)]


def live(lease):
    (row,) = [
        r for r in budget.ledger()["leases"] if all(r[k] == lease[k] for k in ("node", "pid", "start"))
    ]
    return row


def guard(node, folder):
    lease = p.b.read(folder / "lease.json")
    while True:
        try:
            row = live(lease["reservation"])
            if "elapsed" in row:
                return
            os.kill(row["pid"], 0)
            if (
                time.time() < row["start"] + row["reserved"] - 60
                and time.time() - (folder / "monitor.log").stat().st_mtime < 900
            ):
                time.sleep(20)
                continue
        except ProcessLookupError:
            pass
        except (OSError, ValueError, RuntimeError) as exc:
            print("Ledger/monitor failure", exc, flush=True)
        try:
            if any(ip["id"] == lease["ip"] for ip in cloud.inspect(node)["public_ips"]):
                print("Releasing original lease", flush=True)
                cloud.release(node)
            return
        except (OSError, subprocess.SubprocessError) as exc:
            print("Guard retry", exc, flush=True)
            time.sleep(30)


def start_worker(run, index):
    node = stage.identity(index)
    folder = directory(run, index)
    cloud.WORK = stage.WORK
    with FileLock(folder / "controller.lock", timeout=0), (folder / "monitor.log").open("a") as log:
        os.dup2(log.fileno(), 1)
        os.dup2(log.fileno(), 2)
        (folder / "monitor.pid").write_text(str(os.getpid()) + "\n")
        if (ROOT / run / "abort").exists() or PLAN.exists():
            raise RuntimeError("Closed attempt")
        lease = budget.hold(index, "prepare", 900)
        started = False
        try:
            cloud.start(node, False, bootstrap=True)
            started = True
            state = cloud.inspect(node)
            conn = cloud.ssh(node, state)
            atomic_json(folder / "lease.json", {"reservation": lease, "ip": cloud.address(state)["id"]})
            with (folder / "guard.log").open("a") as guard_log:
                watch = subprocess.Popen(
                    cmd("guard", run, index),
                    start_new_session=True,
                    stdin=subprocess.DEVNULL,
                    stdout=guard_log,
                    stderr=subprocess.STDOUT,
                )
                (folder / "guard.pid").write_text(str(watch.pid) + "\n")
            addr = transfer.prepare(index, conn)
            atomic_json(folder / "ready.json", {"address": addr, "lease": lease})
            print("Waiting for direct distribution", flush=True)
            while not PLAN.exists():
                if (
                    (ROOT / run / "abort").exists()
                    or time.time() - lease["start"] > 640
                    or watch.poll() is not None
                ):
                    raise RuntimeError("Aborted or stalled staging")
                time.sleep(2)
            spec = p.b.read(PLAN)
            slot = spec["nodes"].index(index) + 1
            row = live(lease)
            assigned = spec["assignment"]
            if (
                spec["run"] != run
                or row["phase"] != "fit"
                or row["keys"] != assigned["shards"][slot - 1]
                or row["reserved"] != assigned["seconds"][slot - 1]
                or watch.poll() is not None
            ):
                raise ValueError("Wrong live reservation")
            end = int(lease["start"] + row["reserved"] - 180)
            dest = ROOT / f"node{slot}"
            dest.mkdir(exist_ok=True, parents=True)
            cloud.MIRROR, cloud.UNIT, cloud.RUNS = dest.resolve(), UNIT, str(dest)
            stage.remote(
                conn,
                f"""cd {stage.WORK}
install -d -o tokop -g tokop -m 700 {ROOT} {dest}
test ! -e {PLAN}
runuser -u tokop -- tee {PLAN} >/dev/null
echo "{digest(PLAN)}  {PLAN}" | sha256sum -c -
systemd-run --unit={UNIT} --remain-after-exit --uid=tokop --working-directory={stage.WORK} --setenv=HOME=/srv/tokop --setenv=PYTHONPATH={stage.WORK}/src --setenv=OMP_NUM_THREADS=4 --setenv=OPENBLAS_NUM_THREADS=3 --property=UMask=0077 --property=RuntimeMaxSec={int(end - time.time())} /bin/bash -c 'set -eo pipefail; .venv/bin/python -u scripts/m_shard.py {slot} {end} 2>&1 | tee -a {dest}/campaign.log'""",
                blob=PLAN.read_bytes(),
            )
            print("Shard", slot, row["keys"], flush=True)
            cloud.watch(conn, hours=(end - time.time() + 60) / 3600)
            for key in row["keys"]:
                meta = shard.metadata(assigned, p.b.read(PROFILE), key, digest(PLAN))
                fit.verified(dest / "campaign" / key, meta)
        finally:
            if started:
                cloud.release(node)
            print("Aggregate charged or reserved s", budget.settle(lease), flush=True)
        (dest / "complete").write_text(digest(PLAN) + "\n")


def seal(run, available):
    indices = sorted(available)
    if not indices or indices[0] != 1:
        raise RuntimeError("M-0 source unavailable")
    connections = {}
    for i in indices:
        node = stage.identity(i)
        server = cloud.inspect(node)
        if (
            server["state"] != "running"
            or cloud.address(server)["id"] != p.b.read(directory(run, i) / "lease.json")["ip"]
        ):
            raise RuntimeError("Changed allocation")
        connections[i] = cloud.ssh(node, server)
    transfer.distribute(connections, {i: available[i]["address"] for i in indices})
    book = budget.ledger()
    prior = book["acquisition"]["seconds"] + sum(
        budget.spent(r) for r in book["leases"] if "elapsed" in r
    )
    plan = shard.assignment(p.b.read(PROFILE), prior, len(indices), 900)
    spec = {
        "assignment": plan,
        "nodes": indices,
        "run": run,
        "profile_sha256": digest(PROFILE),
        "configuration_sha256": digest(CONFIG),
    }
    charged = budget.activate([available[i]["lease"] for i in indices], plan)
    atomic_json(PLAN, spec)
    print("Sealed", indices, "aggregate reserved hours", round(charged / 3600, 3), flush=True)


def launch():
    check()
    run = time.strftime("launch-%Y%m%d-%H%M%S")
    attempt = ROOT / run
    attempt.mkdir()
    jobs = {}
    try:
        for i in range(1, 5):
            folder = directory(run, i)
            folder.mkdir()
            with (folder / "boot.log").open("a") as log:
                jobs[i] = subprocess.Popen(
                    cmd("worker", run, i), stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT
                )
            # Give the data host priority when Paris is nearly full.
            if i == 1:
                time.sleep(10)
        deadline = time.time() + 370
        ready = {}
        while True:
            pending = []
            for i, job in jobs.items():
                flag = directory(run, i) / "ready.json"
                if job.poll() is not None:
                    ready.pop(i, None)
                    if i == 1:
                        raise RuntimeError("Source startup failed")
                elif flag.exists():
                    ready[i] = p.b.read(flag)
                else:
                    pending.append(i)
            if not pending:
                break
            if time.time() > deadline:
                raise TimeoutError("Staging deadline")
            time.sleep(3)
        print("Prepared nodes", sorted(ready), flush=True)
        seal(run, ready)
    finally:
        if not PLAN.exists():
            (attempt / "abort").touch()
        results = {i: job.wait() for i, job in jobs.items()}
        print("Worker exits", results, flush=True)
    spec = p.b.read(PLAN)
    if any(results[i] for i in spec["nodes"]):
        raise RuntimeError("Review incomplete assignments")
    for slot in range(1, len(spec["nodes"]) + 1):
        if (ROOT / f"node{slot}" / "complete").read_text().strip() != digest(PLAN):
            raise ValueError("Missing shard")
    (ROOT / "complete").write_text(digest(PLAN) + "\n")


if __name__ == "__main__":

    def interrupt(sig, frame):
        raise SystemExit(128 + sig)

    signal.signal(signal.SIGTERM, interrupt)
    signal.signal(signal.SIGHUP, interrupt)
    os.umask(0o077)
    ROOT.mkdir(exist_ok=True, parents=True)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("launch", "check", "worker", "guard"))
    parser.add_argument("--run")
    parser.add_argument("--node", type=int, choices=range(1, 5))
    args = parser.parse_args()
    if args.action == "check":
        check()
    elif args.action == "launch":
        with FileLock(ROOT / "controller.lock", timeout=0):
            launch()
    else:
        if (
            not args.run
            or Path(args.run).name != args.run
            or not args.run.startswith("launch-")
            or args.node is None
        ):
            raise ValueError("Invalid run")
        if args.action == "worker":
            start_worker(args.run, args.node)
        else:
            guard(stage.identity(args.node), directory(args.run, args.node))
