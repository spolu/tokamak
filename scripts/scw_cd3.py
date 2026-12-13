"""One-time, strictly smaller replacement for the stopped 60-fit C2/D2 schedule."""

import argparse
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import cd_screen as s
import m_fit
import scw_cd as original
import scw_followup as guard
import scw_h100 as cloud
import scw_m as stage
from filelock import FileLock
from scw_m_profile import bundle

from tokop.cli.budget import atomic_json
from tokop.data.source import digest

read = s.b.read
BOOK = s.BASE / "leases.json"
NODES = s.cp.NODES


def document():
    parent = original.book()
    spec = s.amended()
    if (
        len(parent) != 4
        or {r["node"] for r in parent} != set(NODES)
        or any("elapsed" not in r or r["run"] != s.ROOT.name for r in parent)
        or spec["fingerprint"] != original.fingerprint()
    ):
        raise RuntimeError("Verify parent allocation closure")
    prior = {str(r["node"]): r["elapsed"] for r in parent}
    cuts = {}
    for i in NODES:
        n = str(i)
        root = s.ROOT / f"train{i}" / "campaign"
        cut = cuts[n] = read(root / "cut.json")
        key = spec["plan"]["shards"][n][0]
        if (
            key != cut["key"]
            or digest(root / key / "curve.json") != cut["sha256"]["curve.json"]
            or len(read(root / key / "curve.json")) != cut["epochs"]
            or list(root.glob("*/scores.json"))
            or digest(root / "budget.json") != cut["sha256"]["budget.json"]
            or digest(root / "campaign.json") != cut["sha256"]["campaign.json"]
            or set(read(root / "budget.json")) != {key, "setup"}
            or sum(read(root / "budget.json").values())
            + sum(read(s.ROOT / f"probe{i}/campaign/budget.json").values())
            > prior[n]
        ):
            raise ValueError("Check prior epoch cut and charging")
    return {
        "parent": s.SHA,
        "prior": prior,
        "ledger_sha256": digest(original.BOOK),
        "seeds": list(s.SEEDS),
        "plan": spec["plan"],
        "cuts": cuts,
        "worker_sha256": digest(s.WORKER),
        "controller_sha256": digest(Path(__file__)),
    }


def check():
    if s.PLAN.exists() or BOOK.exists():
        raise FileExistsError("Screen already admitted")
    doc = document()
    for i in NODES:
        server = cloud.inspect(stage.identity(i))
        if (
            server["state"] not in ("stopped", "archived")
            or not server["protected"]
            or server["public_ips"]
        ):
            raise RuntimeError("Expected released M hosts")
    print(
        "Verified parent cut epochs",
        [x["epochs"] for x in doc["cuts"].values()],
        "charged H100-h",
        sum(doc["prior"].values()) / 3600,
        "total reserved H100-h",
        sum(doc["plan"]["seconds"].values()) / 3600,
        flush=True,
    )
    return doc


def row(index):
    return read(BOOK)[str(index)]


def settle(index):
    with FileLock(s.BASE / "ledger.lock", timeout=10):
        book = read(BOOK)
        entry = book[str(index)]
        if "elapsed" in entry:
            raise RuntimeError("Double settlement")
        entry["elapsed"] = time.time() - entry["start"]
        atomic_json(BOOK, book)
        if not 0 < entry["elapsed"] <= entry["reserved"]:
            raise RuntimeError("Exceeded replacement reservation")


def command(action, index):
    return [sys.executable, "-u", __file__, action, str(index)]


def worker(index):
    node = stage.identity(index)
    cloud.WORK = stage.WORK
    n = str(index)
    folder = s.BASE / f"m{index}"
    dest = s.BASE / f"train{index}"
    with FileLock(folder / "worker.lock", timeout=0), (folder / "monitor.log").open("a") as log:
        os.dup2(log.fileno(), 1)
        os.dup2(log.fileno(), 2)
        doc = document()
        entry = row(index)
        sha = digest(s.PLAN)
        if (
            doc != read(s.PLAN)
            or entry["plan_sha256"] != sha
            or "elapsed" in entry
            or time.time() - entry["start"] > 90
            or entry["keys"] != doc["plan"]["shards"][n]
            or entry["reserved"] + doc["prior"][n] != doc["plan"]["seconds"][n]
        ):
            raise ValueError("Invalid replacement lease")
        end = int(entry["start"] + entry["reserved"] - 180)
        started = False
        try:
            print("Starting", n, entry["keys"], flush=True)
            for attempt in range(3):
                try:
                    cloud.start(node, False)
                    started = True
                    break
                except (OSError, subprocess.SubprocessError):
                    if attempt == 2 or time.time() - entry["start"] > 350:
                        raise
                    time.sleep(20)
            server = cloud.inspect(node)
            conn = cloud.ssh(node, server)
            atomic_json(
                folder / "lease.json",
                {"pid": os.getpid(), "ip": cloud.address(server)["id"], "end": end + 100},
            )
            with (folder / "guard.log").open("a") as f:
                watch = subprocess.Popen(
                    command("guard", index),
                    stdout=f,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                    stdin=subprocess.DEVNULL,
                )
            (folder / "guard.pid").write_text(str(watch.pid))
            checks = doc["cuts"][n]["sha256"]
            key = entry["keys"][0]
            prev = s.ROOT / f"train{index}" / "campaign"
            stage.remote(
                conn,
                f"""cd {stage.WORK}
test ! -e {s.BASE}
test "$(df -B1 --output=avail . | tail -1)" -gt 10000000000
echo "{s.SHA}  {s.PARENT}" | sha256sum -c -
echo "{checks["latest.pt"]}  {prev / key}/latest.pt" | sha256sum -c -
echo "{checks["latest.pt"]}  {s.ROOT}/cut{index}/latest.pt" | sha256sum -c -
runuser -u tokop -- tar xf - --no-same-owner
echo "{sha}  {s.PLAN}" | sha256sum -c -
echo "{doc["worker_sha256"]}  {s.WORKER}" | sha256sum -c -
install -d -o tokop -g tokop -m 700 {dest}
""",
                blob=bundle([s.WORKER, s.PLAN]),
            )
            if watch.poll() is not None or time.time() - entry["start"] > 700:
                raise RuntimeError("Check startup time and watchdog")
            dest.mkdir()
            unit = "tokop-cd-three-" + s.ROOT.name
            cloud.UNIT, cloud.MIRROR, cloud.RUNS = unit, dest.resolve(), str(dest)
            stage.remote(
                conn,
                f"""cd {stage.WORK}
systemd-run --unit={unit} --remain-after-exit --uid=tokop --working-directory={stage.WORK} --setenv=HOME=/srv/tokop --setenv=PYTHONPATH={stage.WORK}/src --setenv=OMP_NUM_THREADS=4 --setenv=OPENBLAS_NUM_THREADS=3 --property=UMask=0077 --property=RuntimeMaxSec={int(end - time.time())} /bin/bash -c 'set -eo pipefail; .venv/bin/python -u scripts/cd_screen.py {index} {end} 2>&1 | tee -a {dest}/campaign.log'""",
            )
            cloud.watch(conn, hours=(end - time.time() + 45) / 3600)
            spec = s.amended()
            for key in entry["keys"]:
                m_fit.verified(dest / "campaign" / key, s.cp.metadata(spec, key, s.SHA))
        finally:
            if started:
                cloud.release(node)
            state = cloud.inspect(node)
            if (
                state["state"] not in ("stopped", "archived")
                or state["public_ips"]
                or not state["protected"]
            ):
                raise RuntimeError("Verify GPU release")
            settle(index)
        (folder / "complete").write_text(sha + "\n")


def launch():
    doc = check()
    atomic_json(s.PLAN, doc)
    sha = digest(s.PLAN)
    start = time.time()
    book = {
        n: {
            "start": start,
            "keys": keys,
            "reserved": doc["plan"]["seconds"][n] - doc["prior"][n],
            "plan_sha256": sha,
        }
        for n, keys in doc["plan"]["shards"].items()
    }
    atomic_json(BOOK, book)
    print("Sealed", sha, "36 fits", flush=True)
    jobs = {}
    for i in NODES:
        folder = s.BASE / f"m{i}"
        folder.mkdir()
        with (folder / "boot.log").open("a") as log:
            jobs[i] = subprocess.Popen(
                command("worker", i), stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT
            )
    results = {i: j.wait() for i, j in jobs.items()}
    print("Worker exits", results, flush=True)
    if any(results.values()) or any(
        (s.BASE / f"m{i}" / "complete").read_text().strip() != sha for i in NODES
    ):
        raise RuntimeError("Review screen")
    total = sum(doc["prior"].values()) + sum(r["elapsed"] for r in read(BOOK).values())
    if total > sum(doc["plan"]["seconds"].values()):
        raise RuntimeError("Check total allocation")
    (s.BASE / "complete").write_text(sha + "\n")
    print("All 36 fits retrieved. Cumulative H100-hours", total / 3600, flush=True)


if __name__ == "__main__":

    def interrupt(sig, frame):
        raise SystemExit(128 + sig)

    signal.signal(signal.SIGTERM, interrupt)
    signal.signal(signal.SIGHUP, interrupt)
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("check", "launch", "worker", "guard"))
    parser.add_argument("node", nargs="?", type=int, choices=NODES)
    args = parser.parse_args()
    if args.action == "check":
        check()
    elif args.action == "launch":
        s.BASE.mkdir(exist_ok=True)
        with FileLock(s.BASE / "controller.lock", timeout=0):
            launch()
    elif args.node is None:
        raise ValueError("Node required")
    elif args.action == "worker":
        worker(args.node)
    else:
        guard.RUNS = str(s.BASE / f"m{args.node}")
        guard.guard(stage.identity(args.node))
