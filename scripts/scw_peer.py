"""Run the past-only stage on a separately provisioned H100, then profile Stage B on it."""

import argparse
import hashlib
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

import scw_followup as follow
import scw_h100 as cloud

HOME = "/srv/tokop"
WORK = HOME + "/past"
RUNS = follow.RUNS
ROOT = Path(RUNS)
LOCAL = cloud.LOCAL / "peer"
PEER = ROOT / "peer"
UNIT = "tokop-past"
SECONDS = 6 * 3600
UV_SHA = "d86fc2769298a09dcd6d3a93b7765e3d12671426199e3812e374b99c7be4f53c"


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def package():
    """Only software, pinned lock and audit. Data transfer is a separate allowlist."""
    buf = io.BytesIO(follow.bundle())
    with tarfile.open(fileobj=buf, mode="a") as out:
        for path in [
            "scripts/followup_peer.py",
            "scripts/probe_capacity.py",
            ".python-version",
            "pyproject.toml",
        ]:
            if Path(path).is_symlink():
                raise ValueError(path)
            out.add(path, recursive=False)
    return buf.getvalue()


def data_files():
    audit = json.loads(Path("artifacts/full/audit.json").read_text())
    hashes = {**audit["sha256"], "manifest.json": audit["manifest_sha256"]}
    if set(hashes) != {"train.npz", "val.npz", "isolated.npz", "sustained.npz", "manifest.json"}:
        raise ValueError("Changed transfer list")
    files = []
    for name, value in hashes.items():
        path = Path("artifacts/runs/full/data") / name
        if path.is_symlink() or sha(path) != value:
            raise ValueError(path)
        files.append(str(path))
    return files


def deploy(conn, archive, files, expected):
    def shell(cmd, data=None, timeout=90):
        subprocess.run([*conn, cmd], input=data, check=True, timeout=timeout)

    def transfer(paths, target):
        subprocess.run(
            ["rsync", "-rt", "-e", shlex.join(conn[:-1]), *paths, conn[-1] + ":" + target],
            timeout=420,
            check=True,
        )

    shell(
        f"""set -eu
cloud-init status --wait || test $? = 2
test ! -e {WORK}/{RUNS}/campaign/probe.json
if ! id tokop >/dev/null 2>&1; then useradd -r -d {HOME} -s /bin/bash tokop; fi
install -d -m 700 -o tokop -g tokop {HOME} {WORK} {WORK}/artifacts {WORK}/artifacts/full {WORK}/artifacts/runs {WORK}/artifacts/runs/full {WORK}/artifacts/runs/full/data {WORK}/{RUNS}
cd {WORK}
runuser -u tokop -- tar xf - --no-same-owner
df -h .
command -v rsync
""",
        archive,
        180,
    )
    transfer([str(LOCAL / "uv-linux")], "/root/tokop-uv")
    shell(f"""set -eu
echo '{UV_SHA}  /root/tokop-uv' | sha256sum -c -
install -m 755 /root/tokop-uv /usr/local/bin/uv
cd {WORK}
systemd-run --unit=tokop-past-sync --remain-after-exit --uid=tokop --working-directory={WORK} --setenv=HOME={HOME} --property=UMask=0077 /usr/local/bin/uv sync --locked --no-dev --python 3.12.8
""")
    transfer(files, WORK + "/artifacts/runs/full/data/")
    shell(
        f"""set -eu
cd {WORK}
chown -R tokop:tokop artifacts/runs/full/data
while [ "$(systemctl show tokop-past-sync -p SubState --value)" = running ]; do sleep 3; done
journalctl -u tokop-past-sync -n 8 --no-pager
test "$(systemctl show tokop-past-sync -p SubState --value)" = exited
test -x .venv/bin/python
systemd-run --unit={UNIT} --remain-after-exit --uid=tokop --working-directory={WORK} --setenv=HOME={HOME} --setenv=PYTHONPATH={WORK}/src --property=UMask=0077 --property=RuntimeMaxSec={SECONDS} /bin/bash -c 'set -eo pipefail; ( .venv/bin/python -u scripts/followup_peer.py {expected} && .venv/bin/python -u scripts/probe_capacity.py && cp {RUNS}/gate/campaign/budget.json {RUNS}/campaign/probe-budget.json && cp {RUNS}/gate/campaign/gate.json {RUNS}/campaign/probe.json ) 2>&1 | tee -a {RUNS}/campaign.log'
""",
        timeout=420,
    )


def launch(node):
    if (PEER / "campaign/probe.json").exists():
        raise FileExistsError("Peer already completed")
    if (ROOT / "campaign/budget-past.json").exists():
        raise RuntimeError("Past stage already started on primary")
    if sha(LOCAL / "uv-linux") != UV_SHA:
        raise ValueError("Unexpected uv binary")
    expected = sha(ROOT / "campaign/campaign.json")
    files = data_files()
    archive = package()
    cloud.start(node, False, bootstrap=True)
    try:
        s = cloud.inspect(node)
        conn = cloud.ssh(node, s)
        lease = {"pid": os.getpid(), "ip": cloud.address(s)["id"], "end": time.time() + SECONDS}
        (PEER / "lease.json").write_text(json.dumps(lease))
        with (PEER / "guard.log").open("a") as log:
            guard = subprocess.Popen(
                [sys.executable, "-u", __file__, "guard"],
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                stdin=subprocess.DEVNULL,
            )
            (PEER / "guard.pid").write_text(str(guard.pid) + "\n")
        print(
            "Peer lease guarded. Installing locked environment and transferring audited inputs.",
            flush=True,
        )
        deploy(conn, archive, files, expected)
        if guard.poll() is not None:
            raise RuntimeError("Peer watchdog unavailable")
        cloud.WORK, cloud.RUNS, cloud.MIRROR, cloud.UNIT = WORK, RUNS, PEER.resolve(), UNIT
        cloud.watch(conn, hours=SECONDS / 3600)
    finally:
        cloud.release(node)


def peer():
    original = json.loads((cloud.LOCAL / "node.json").read_text())
    node = json.loads((LOCAL / "node.json").read_text())
    if (
        node.get("name") != "tokop-h100-past"
        or node["server"] == original["server"]
        or node["volume"] == original["volume"]
        or node["group"] != original["group"]
        or node["alias"] == original["alias"]
    ):
        raise ValueError("Require separate peer and disk in approved SSH group")
    return node


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("launch", "guard", "status", "stop"))
    args = parser.parse_args()
    os.umask(0o077)
    node = peer()
    cloud.LOCAL = LOCAL
    follow.RUNS = str(PEER)
    PEER.mkdir(exist_ok=True, parents=True)
    if args.action == "launch":

        def interrupt(sig, frame):
            raise SystemExit(128 + sig)

        signal.signal(signal.SIGTERM, interrupt)
        launch(node)
    elif args.action == "guard":
        follow.guard(node)
    elif args.action == "stop":
        cloud.release(node)
    else:
        s = cloud.inspect(node)
        print(s["name"], s["state"], "protected:", s["protected"], "IPs:", len(s["public_ips"]))
