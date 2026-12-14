"""Profile all 12 C2/D2 arms, seal a whole matched plan, train on the four retained M nodes."""

import argparse
import math
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import cd_plan as cp
import m_batches as b
import m_fit
import m_profile as p
import scw_h100 as cloud
import scw_m as stage
from filelock import FileLock
from scw_m_profile import bundle

from tokop.cli.budget import atomic_json
from tokop.data.source import digest

ROOT = cp.BASE
BOOK = ROOT / "leases.json"
TOTAL = cp.TOTAL * len(cp.cd.ORDER)
NODES = cp.NODES


def book():
    if not BOOK.exists():
        if any(ROOT.glob("[0-9]*/m*/monitor.log")):
            raise RuntimeError("Missing prior accounting")
        return []
    return b.read(BOOK)


def charge(rows):
    amounts = [r.get("elapsed", r["reserved"]) for r in rows]
    if not all(math.isfinite(x) and x > 0 for x in amounts):
        raise ValueError("Invalid lease duration")
    return sum(amounts)


def reserve(run):
    with FileLock(ROOT / "ledger.lock", timeout=10):
        rows = book()
        if (
            any("elapsed" not in r or r["keys"] for r in rows)
            or any(ROOT.glob("[0-9]*/plan.json"))
            or any(r["run"] == run for r in rows)
        ):
            raise RuntimeError("Existing plan or unreconciled allocation")
        now = time.time()
        rows.extend(
            {"run": run, "node": node, "start": now, "reserved": cp.SETUP, "keys": []} for node in NODES
        )
        if charge(rows) > TOTAL:
            raise RuntimeError("No setup allowance")
        atomic_json(BOOK, rows)


def lease(run, node):
    (row,) = [x for x in book() if (x["run"], x["node"]) == (run, node)]
    return row


def settle(run, node):
    with FileLock(ROOT / "ledger.lock", timeout=10):
        rows = book()
        (row,) = [x for x in rows if (x["run"], x["node"]) == (run, node) and "elapsed" not in x]
        row["elapsed"] = time.time() - row["start"]
        amount = charge(rows)
        atomic_json(BOOK, rows)
        if amount > TOTAL or row["elapsed"] > row["reserved"]:
            raise RuntimeError("Allocation exceeded reserve")


def fingerprint():
    ref = b.read(p.ROOT / "campaign.json")
    old = b.read(p.BASE / "training/plan.json")["assignment"]["code"]
    if (
        p.software() != ref["software"]
        or {k.parent.name: digest(k) for k in p.SUMMARIES} != ref["payload"]
        or old["scripts/m_fit.py"] != digest(Path("scripts/m_fit.py"))
    ):
        raise ValueError("M-1 dependencies changed")
    return {**ref, "cd_software": cp.inputs()}


def seal(run):
    base = ROOT / run
    profiles = {}
    for node in NODES:
        path = base / f"probe{node}" / "campaign"
        shard = b.read(path / "profile.json")
        if (
            set(shard) != set(cp.probe_arms(node))
            or b.read(path / "campaign.json") != fingerprint()
            or (base / f"m{node}" / "ready").read_text().strip() != digest(path / "profile.json")
        ):
            raise ValueError("Unverified profile or runtime")
        profiles.update(shard)
    with FileLock(ROOT / "ledger.lock", timeout=10):
        rows = book()
        pending = [r for r in rows if "elapsed" not in r]
        if (
            len(pending) != 4
            or {r["node"] for r in pending} != set(NODES)
            or any(
                r["run"] != run or r["keys"] or time.time() - r["start"] > cp.SETUP - 450
                for r in pending
            )
        ):
            raise RuntimeError("Check staging leases")
        prior = charge([r for r in rows if "elapsed" in r])
        plan = cp.admit(profiles, prior)
        for row in pending:
            n = str(row["node"])
            row.update(keys=plan["shards"][n], reserved=plan["seconds"][n])
        if charge(rows) > TOTAL or {k for r in pending for k in r["keys"]} != cp.GRID:
            raise RuntimeError("Invalid full reservation")
        spec = {"plan": plan, "profiles": profiles, "fingerprint": fingerprint(), "run": run}
        atomic_json(BOOK, rows)
        atomic_json(base / "plan.json", spec)
    print(
        "Sealed",
        len(cp.GRID),
        "fits",
        plan["epochs"],
        "epochs; aggregate reserve hours",
        round(charge(rows) / 3600, 3),
        flush=True,
    )


def check():
    if (
        any("elapsed" not in r or r["keys"] for r in book())
        or any(ROOT.glob("[0-9]*/plan.json"))
        or shutil.disk_usage(".").free < 50000000000
    ):
        raise RuntimeError("Review previous work or free space")
    fingerprint()
    bundle(cp.EXTRA)
    for i in NODES:
        node = stage.identity(i)
        server = cloud.inspect(node)
        if (
            server["state"] not in ("stopped", "archived")
            or not server["protected"]
            or server["public_ips"]
            or not (cloud.LOCAL / "known_hosts").is_file()
        ):
            raise RuntimeError("Expected protected, released M node")
    print(
        "Verified four retained M hosts, software, pilot and inputs; prior seconds",
        charge(book()),
        flush=True,
    )


def command(action, run, node):
    return [sys.executable, "-u", __file__, action, run, str(node)]


def guard(run, index):
    node = stage.identity(index)
    folder = ROOT / run / f"m{index}"
    pid = int((folder / "monitor.pid").read_text())
    while True:
        try:
            row = lease(run, index)
            if "elapsed" in row:
                return
            os.kill(pid, 0)
            if (
                time.time() < row["start"] + row["reserved"] - 60
                and time.time() - (folder / "monitor.log").stat().st_mtime < 900
            ):
                time.sleep(20)
                continue
        except ProcessLookupError:
            pass
        except (OSError, ValueError, RuntimeError) as err:
            print("Monitor failure", err, flush=True)
        try:
            server = cloud.inspect(node)
            if "elapsed" in lease(run, index):
                return
            if (
                (folder / "ip").exists()
                and server["public_ips"]
                and cloud.address(server)["id"] != (folder / "ip").read_text()
            ):
                raise RuntimeError("Different allocation")
            if (
                server["public_ips"]
                or not server["protected"]
                or server["state"] not in ("stopped", "archived")
            ):
                cloud.release(node)
            return
        except (OSError, subprocess.SubprocessError) as exc:
            print("Guard retry", exc, flush=True)
            time.sleep(25)


def service(conn, run, index, phase, end):
    unit = f"tokop-cd-{phase}-{run}"
    dest = ROOT / run / f"{phase}{index}"
    dest.mkdir(exist_ok=True, parents=True)
    cloud.MIRROR, cloud.UNIT, cloud.RUNS = dest.resolve(), unit, str(dest)
    remaining = int(end - time.time())
    if remaining < 240:
        raise TimeoutError("Insufficient reservation")
    stage.remote(
        conn,
        f"""cd {stage.WORK}
test ! -e {dest}
install -d -o tokop -g tokop -m 700 {dest}
systemd-run --unit={unit} --remain-after-exit --uid=tokop --working-directory={stage.WORK} --setenv=HOME=/srv/tokop --setenv=PYTHONPATH={stage.WORK}/src --setenv=OMP_NUM_THREADS=4 --setenv=OPENBLAS_NUM_THREADS=3 --property=UMask=0077 --property=RuntimeMaxSec={remaining} /bin/bash -c 'set -eo pipefail; .venv/bin/python -u scripts/cd_run.py {phase} {index} {run} {end} 2>&1 | tee -a {dest}/campaign.log'""",
    )
    cloud.watch(conn, hours=(remaining + 45) / 3600)


def worker(run, index):
    node = stage.identity(index)
    cloud.WORK = stage.WORK
    base = ROOT / run
    folder = base / f"m{index}"
    path = base / "plan.json"
    with FileLock(folder / "worker.lock", timeout=0), (folder / "monitor.log").open("a") as log:
        os.dup2(log.fileno(), 1)
        os.dup2(log.fileno(), 2)
        (folder / "monitor.pid").write_text(str(os.getpid()))
        row = lease(run, index)
        if (
            path.exists()
            or (base / "abort").exists()
            or "elapsed" in row
            or row["keys"]
            or time.time() - row["start"] > 90
        ):
            raise RuntimeError("Stale deployment")
        with (folder / "guard.log").open("a") as guard_log:
            watch = subprocess.Popen(
                command("guard", run, index),
                start_new_session=True,
                stdin=subprocess.DEVNULL,
                stdout=guard_log,
                stderr=subprocess.STDOUT,
            )
            (folder / "guard.pid").write_text(str(watch.pid))
        started = False
        try:
            print("Requesting M", index, flush=True)
            cloud.start(node, False)
            started = True
            state = cloud.inspect(node)
            (folder / "ip").write_text(cloud.address(state)["id"])
            conn = cloud.ssh(node, state)
            if watch.poll() is not None or (base / "abort").exists():
                raise RuntimeError("Staging cancelled")
            checks = "\n".join(f"{sha}  {key}" for key, sha in cp.inputs().items())
            stage.remote(
                conn,
                f"""cd {stage.WORK}
test -s {p.b.PAYLOAD}/train/train.npz
test -s {p.b.PAYLOAD}/validation/report.npz
test ! -e {base}
test "$(df -B1 --output=avail . | tail -1)" -gt 13000000000
runuser -u tokop -- tar xf - --no-same-owner
sha256sum --quiet -c <<'CHECKS'
{checks}
CHECKS
runuser -u tokop -- mkdir -m 700 {base}""",
                blob=bundle(cp.EXTRA),
            )
            service(conn, run, index, "probe", int(row["start"] + cp.SETUP - 520))
            probe = base / f"probe{index}" / "campaign"
            if b.read(probe / "campaign.json") != fingerprint():
                raise ValueError("Wrong remote fingerprint")
            (folder / "ready").write_text(digest(probe / "profile.json") + "\n")
            print("Waiting for all arms", flush=True)
            while not path.exists():
                if (
                    time.time() - row["start"] > cp.SETUP - 425
                    or (base / "abort").exists()
                    or watch.poll() is not None
                ):
                    raise RuntimeError("No admission")
                time.sleep(2)
            spec = b.read(path)
            row = lease(run, index)
            if (
                row["keys"] != spec["plan"]["shards"][str(index)]
                or row["reserved"] != spec["plan"]["seconds"][str(index)]
                or watch.poll() is not None
            ):
                raise ValueError("Invalid live reservation")
            stage.remote(
                conn,
                f"""cd {stage.WORK}
test ! -e {path}
runuser -u tokop -- tee {path} >/dev/null
echo "{digest(path)}  {path}" | sha256sum -c -""",
                blob=path.read_bytes(),
            )
            print("Training", row["keys"], flush=True)
            service(conn, run, index, "train", int(row["start"] + row["reserved"] - 180))
            for key in row["keys"]:
                meta = cp.metadata(spec, key, digest(path))
                m_fit.verified(base / f"train{index}" / "campaign" / key, meta)
        finally:
            if started:
                cloud.release(node)
            state = cloud.inspect(node)
            if (
                not state["protected"]
                or state["public_ips"]
                or state["state"] not in ("stopped", "archived")
            ):
                raise RuntimeError("Verify release")
            settle(run, index)
        (folder / "complete").write_text(digest(path) + "\n")


def launch():
    check()
    run = str(int(time.time()))
    base = ROOT / run
    base.mkdir()
    reserve(run)
    jobs = {}
    try:
        for index in NODES:
            folder = base / f"m{index}"
            folder.mkdir()
            with (folder / "boot.log").open("a") as log:
                jobs[index] = subprocess.Popen(
                    command("worker", run, index),
                    stdin=subprocess.DEVNULL,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                )
        print("Probing", run, "on M1–M4", flush=True)
        while True:
            if any(j.poll() is not None for j in jobs.values()):
                raise RuntimeError("Probe worker exited")
            if time.time() - int(run) > cp.SETUP - 450:
                raise TimeoutError("Staging deadline")
            if all((base / f"m{i}" / "ready").is_file() for i in NODES):
                break
            time.sleep(3)
        seal(run)
    finally:
        if not (base / "plan.json").exists():
            (base / "abort").touch()
        results = {i: j.wait() for i, j in jobs.items()}
        print("Worker exits", results, flush=True)
    sha = digest(base / "plan.json")
    if any(results.values()) or any(
        (base / f"m{i}" / "complete").read_text().strip() != sha for i in NODES
    ):
        raise RuntimeError("Incomplete assignments")
    if any("elapsed" not in r for r in book()) or charge(book()) > TOTAL:
        raise RuntimeError("Review final accounting")
    (base / "complete").write_text(sha + "\n")
    print("All 60 fits retrieved; elapsed H100-hours", charge(book()) / 3600, flush=True)


if __name__ == "__main__":

    def interrupt(sig, frame):
        raise SystemExit(128 + sig)

    signal.signal(signal.SIGTERM, interrupt)
    signal.signal(signal.SIGHUP, interrupt)
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("check", "launch", "worker", "guard"))
    parser.add_argument("run", nargs="?")
    parser.add_argument("node", nargs="?", type=int, choices=NODES)
    args = parser.parse_args()
    if args.action == "check":
        check()
    elif args.action == "launch":
        with FileLock(ROOT / "controller.lock", timeout=0):
            launch()
    else:
        if not args.run or not args.run.isdecimal() or args.node is None:
            raise ValueError("Missing reservation")
        (worker if args.action == "worker" else guard)(args.run, args.node)
