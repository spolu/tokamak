"""Deploy only follow-up code. Reuse verified remote arrays and environment, never modify the original job."""

import io
import json
import os
import signal
import subprocess
import tarfile
import time
from pathlib import Path

import scw_h100 as cloud

RUNS = "artifacts/runs/followup"
WORK = "/srv/tokop/followup"
UNIT = "tokop-followup"
SECONDS = 24 * 3600
SCRIPT = "scripts/followup.sh"


def gate_mode():
    """Short, independent profiling lease after all training. No concurrent GPU jobs."""
    global RUNS, WORK, UNIT, SECONDS, SCRIPT
    RUNS = "artifacts/runs/followup/gate"
    WORK = "/srv/tokop/followup-probe"
    UNIT = "tokop-followup-probe"
    SECONDS = 35 * 60
    SCRIPT = "scripts/probe_capacity.py"


def bundle():
    files = [
        *Path("src/tokop").rglob("*.py"),
        Path("scripts/followup_gpu.py"),
        Path(SCRIPT),
        Path("configs/h100.yaml"),
        Path("configs/followup.yaml"),
        Path("configs/pulses.yaml"),
        Path("artifacts/full/audit.json"),
        Path("uv.lock"),
    ]
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as archive:
        for path in files:
            if not path.is_file() or path.is_symlink():
                raise ValueError(path)
            archive.add(path, recursive=False)
    return buf.getvalue()


def launch(node):
    archive = bundle()
    local = Path(RUNS)
    local.mkdir(parents=True, exist_ok=True)
    if SCRIPT.endswith(".py"):
        if (local / "campaign/gate.json").exists():
            raise FileExistsError("Stage B probe already collected")
        if not (local.parent / "campaign.log").read_text().rstrip().endswith("Campaign complete"):
            raise ValueError("Waiting for training to finish")
    cloud.start(node, False)
    try:
        s = cloud.inspect(node)
        conn = cloud.ssh(node, s)
        lease = {"pid": os.getpid(), "ip": cloud.address(s)["id"], "end": time.time() + SECONDS}
        (local / "lease.json").write_text(json.dumps(lease))
        runner = f"/bin/bash {SCRIPT}"
        if SCRIPT.endswith(".py"):
            runner = f"{cloud.WORK}/.venv/bin/python -u {SCRIPT}"
            runner = f"""/bin/bash -c 'set -eo pipefail; export PYTHONPATH={WORK}/src; {runner} 2>&1 | tee -a {RUNS}/campaign.log'"""
        cmd = f"""set -eu
install -d -o tokop -g tokop -m 700 {WORK}
cd {WORK}
runuser -u tokop -- tar xf - --no-same-owner
install -d -o tokop -g tokop -m 700 artifacts/runs/full {RUNS}
test -L artifacts/runs/full/data || ln -s {cloud.WORK}/artifacts/runs/full/data artifacts/runs/full/data
df -h .
systemd-run --unit={UNIT} --remain-after-exit --uid=tokop --working-directory={WORK} --setenv=HOME=/srv/tokop --property=UMask=0077 --property=RuntimeMaxSec={SECONDS} {runner}"""
        subprocess.run([*conn, cmd], input=archive, check=True, timeout=60)
        cloud.WORK, cloud.RUNS, cloud.MIRROR, cloud.UNIT = WORK, RUNS, local.resolve(), UNIT
        cloud.watch(conn, hours=SECONDS / 3600)
    finally:
        cloud.release(node)


def guard(node):
    """Stop only this lease if the original controller dies or stalls."""
    root = Path(RUNS)
    lease = json.loads((root / "lease.json").read_text())
    while True:
        try:
            os.kill(lease["pid"], 0)
            if time.time() < lease["end"] and time.time() - (root / "monitor.log").stat().st_mtime < 900:
                time.sleep(60)
                continue
        except ProcessLookupError:
            pass
        try:
            if any(ip["id"] == lease["ip"] for ip in cloud.inspect(node)["public_ips"]):
                print("Controller unavailable or deadline reached; releasing lease", flush=True)
                cloud.release(node)
            break
        except (OSError, subprocess.SubprocessError) as err:
            print("Guard retry", err, flush=True)
            time.sleep(60)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("launch", "guard"))
    parser.add_argument("--gate", action="store_true", help="profile the 25M stencils only")
    args = parser.parse_args()
    if args.gate:
        gate_mode()
    os.umask(0o077)

    def interrupt(sig, frame):
        raise SystemExit(128 + sig)

    signal.signal(signal.SIGTERM, interrupt)
    node = json.loads((cloud.LOCAL / "node.json").read_text())
    if args.action == "launch":
        launch(node)
    else:
        guard(node)
