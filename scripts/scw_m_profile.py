"""Profile reviewed M-1 code against the retained M-0 payload on its original H100."""

import argparse
import io
import os
import signal
import subprocess
import sys
import tarfile
import time

import m_budget as budget
import m_profile as p
import scw_followup as follow
import scw_h100 as cloud
import scw_m as stage
from filelock import FileLock

from tokop.cli.budget import atomic_json
from tokop.data.source import digest

ROOT = p.ROOT.parent
UNIT = "tokop-m-profile"
SECONDS = 3600
CERTS = ("training", "support", "train-payload", "validation-payload", "validation-sources")


def bundle(paths):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as archive:
        for path in paths:
            if path.is_absolute() or ".." in path.parts or path.is_symlink() or not path.is_file():
                raise ValueError(f"Bad input: {path}")
            archive.add(path, recursive=False)
    return buf.getvalue()


def check():
    if (ROOT / "complete").exists():
        raise FileExistsError("Profile already released")
    if (p.CERT.parent / "complete").read_text().strip() != digest(p.PUBLIC / "M-0-training.json"):
        raise ValueError("Check acquisition closure")
    for name in CERTS:
        if not (p.CERT / f"{name}.json").is_file():
            raise ValueError("Incomplete acquisition evidence")
    if (
        p.b.read(p.CERT / "training.json") != p.b.read(p.PUBLIC / "M-0-training.json")
        or p.b.read(p.CERT / "support.json") != p.b.read(p.PUBLIC / "M-0-support.json")
        or p.b.read(p.CERT / "validation-sources.json")["shots"] != 1357
    ):
        raise ValueError("Changed evidence")
    old = p.ROOT / "campaign.json"
    if old.exists() and p.b.read(old)["software"] != p.software():
        raise ValueError("Existing timing run differs")
    if (p.ROOT / "profile.json").exists() and set(p.b.read(p.ROOT / "profile.json")) == set(p.ARMS):
        raise ValueError("Reconcile completed profile without relaunching")
    inputs = {**p.software(), **{str(f): digest(f) for f in (p.CERT / f"{k}.json" for k in CERTS)}}
    checks = "\n".join(f"{sha}  {key}" for key, sha in inputs.items())
    print(
        "Validated gates and acquisition lease. Charged seconds:",
        round(budget.charged(budget.ledger()), 1),
        flush=True,
    )
    return bundle(p.FILES), checks


def start_guard(node, deadline, folder):
    atomic_json(
        folder / "lease.json",
        {"pid": os.getpid(), "ip": cloud.address(cloud.inspect(node))["id"], "end": deadline},
    )
    with (folder / "guard.log").open("a") as log:
        guard = subprocess.Popen(
            [sys.executable, "-u", __file__, "guard"],
            stdout=log,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            start_new_session=True,
        )
    (folder / "guard.pid").write_text(str(guard.pid) + "\n")
    return guard


def launch(node):
    archive, checks = check()
    server = cloud.inspect(node)
    if not server["protected"] or server["public_ips"] or server["state"] not in ("stopped", "archived"):
        raise RuntimeError("Not a released M-0 host")
    lease = budget.hold(1, "profile", SECONDS)
    deadline = lease["start"] + SECONDS - 180
    started = False
    try:
        cloud.start(node, False)
        started = True
        conn = cloud.ssh(node, cloud.inspect(node))
        guard = start_guard(node, deadline, ROOT)
        stage.remote(
            conn,
            f"""cd {stage.WORK}
test -x .venv/bin/python
test -f {p.CERT}/validation-payload.json
install -d -o tokop -g tokop -m 700 {ROOT}
runuser -u tokop -- tar xf - --no-same-owner
sha256sum --quiet -c <<'CHECKS'
{checks}
CHECKS
test "$(df -B1 --output=avail . | tail -1)" -gt 15000000000
""",
            blob=archive,
        )
        duration = int(deadline - time.time()) - 45
        if duration < 300 or guard.poll() is not None:
            raise RuntimeError("Review startup or watchdog")
        stage.remote(
            conn,
            f"""cd {stage.WORK}
systemd-run --unit={UNIT} --remain-after-exit --uid=tokop --working-directory={stage.WORK} --setenv=HOME=/srv/tokop --setenv=PYTHONPATH={stage.WORK}/src --setenv=OMP_NUM_THREADS=4 --setenv=OPENBLAS_NUM_THREADS=3 --property=UMask=0077 --property=RuntimeMaxSec={duration} /bin/bash -c 'set -eo pipefail; .venv/bin/python -u scripts/m_profile.py 2>&1 | tee -a {ROOT}/campaign.log'""",
        )
        cloud.watch(conn, hours=(deadline - time.time()) / 3600)
    finally:
        if started:
            cloud.release(node)
        print("Charged aggregate seconds", budget.settle(lease), flush=True)
    if p.b.read(p.ROOT / "campaign.json")["software"] != p.software():
        raise ValueError("Wrong remote fingerprint")
    profiles = p.b.read(p.ROOT / "profile.json")
    if set(profiles) != set(p.ARMS) or not (p.ROOT / "payload-audit.json").is_file():
        raise ValueError("Incomplete timing archive")
    for r in profiles.values():
        recompute = p.estimates(r["updates_s"], r["validation_s"], r["checkpoint"], r["panel_s"], 56410)
        if any(abs(r[k] - v) > 1e-8 for k, v in recompute.items()):
            raise ValueError("Projection mismatch")
    (ROOT / "complete").write_text(digest(p.ROOT / "profile.json") + "\n")
    print("All timing profiles retrieved; no training launch", flush=True)


def main(action):
    node = stage.identity(1)
    ROOT.mkdir(exist_ok=True, parents=True)
    cloud.WORK, cloud.RUNS, cloud.MIRROR, cloud.UNIT = stage.WORK, str(ROOT), ROOT.resolve(), UNIT
    follow.RUNS = str(ROOT)
    if action == "guard":
        follow.guard(node)
    elif action == "check":
        check()
    else:

        def interrupt(sig, frame):
            raise SystemExit(128 + sig)

        signal.signal(signal.SIGTERM, interrupt)
        signal.signal(signal.SIGHUP, interrupt)
        with FileLock(ROOT / "controller.lock", timeout=0), (ROOT / "monitor.log").open("a") as log:
            os.dup2(log.fileno(), 1)
            os.dup2(log.fileno(), 2)
            (ROOT / "monitor.pid").write_text(str(os.getpid()) + "\n")
            launch(node)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("launch", "check", "guard"))
    main(parser.parse_args().action)
