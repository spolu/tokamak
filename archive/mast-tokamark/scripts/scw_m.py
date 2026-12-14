"""M-0 acquisition controller for the first dedicated H100. No training or automatic chains."""

import argparse
import io
import os
import shlex
import signal
import subprocess
import sys
import tarfile
import time
from pathlib import Path

import m_acquire as stage
import m_data as data
import m_zero
import scw_followup as follow
import scw_h100 as cloud
import scw_peer as peer
from filelock import FileLock

from tokop.cli.budget import TOTAL, atomic_json
from tokop.data.source import digest

LOCAL = cloud.LOCAL
WORK = "/srv/tokop/m"
UNIT = "tokop-m-acquisition"
ROOT = stage.ROOT
LIMIT = 2 * 3600
RESERVE = data.PRIVATE / "acquisition-ledger.json"
HISTORY = Path("artifacts/runs/next/history")


def identity(index):
    if index not in (1, 2, 3, 4):
        raise ValueError("Only four dedicated M nodes authorized")
    folder = LOCAL / f"m{index}"
    node = stage.read(folder / "node.json")
    others = [
        stage.read(path)
        for path in [LOCAL / "node.json", LOCAL / "peer/node.json", *LOCAL.glob("m[1-4]/node.json")]
        if path != folder / "node.json"
    ]
    if (
        node["name"] != f"tokop-h100-m{index}"
        or node["alias"] != node["name"]
        or any(node[k] == other[k] for other in others for k in ("alias", "server", "volume"))
        or any(node["group"] != o["group"] for o in others)
    ):
        raise ValueError("Refuse to reuse a server, disk, host key alias or unapproved group")
    cloud.LOCAL = folder
    return node


def seed_manifest():
    manifest = data.manifest()
    allowed = {str(i) for i in manifest["train"]}
    archives = sorted(data.CACHE.glob("*.zip"))
    if not archives or any(p.is_symlink() or p.stem not in allowed for p in archives):
        raise ValueError("Only complete training archives may be transferred")
    seed = {
        "hashes": {p.stem: digest(p) for p in archives},
        "sizes": {p.stem: p.stat().st_size for p in archives},
        "manifest_sha256": digest(data.DATA / "manifest.json"),
    }
    stage.validate_seed(seed, manifest)
    path = ROOT / "seed.json"
    if path.exists() and stage.read(path) != seed:
        raise ValueError("Changed migration inputs")
    atomic_json(path, seed)
    return archives


def package():
    paths = [
        *Path("src/tokop").rglob("*.py"),
        *(
            Path("scripts") / f"{key}.py"
            for key in ("m_acquire", "m_data", "m_payload", "m_zero", "energy_data", "energy_geometry")
        ),
        *(Path("configs") / f"{key}.yaml" for key in ("m1", "h100", "pulses")),
        Path("pyproject.toml"),
        Path("uv.lock"),
        Path(".python-version"),
        data.DATA / "manifest.json",
        data.REPORT / "audit.json",
        ROOT / "seed.json",
        Path("artifacts/next/07-history.json"),
        m_zero.BASIS,
        m_zero.SCHEMA,
        *(data.PRIVATE / f"sources-{key}.json" for key in ("development", "audit")),
        *(data.PUBLIC / f"M-0-{key}.json" for key in ("development", "audit")),
        data.PUBLIC / "M-1-smoke.json",
    ]
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as archive:
        for path in sorted(paths):
            if path.is_symlink() or not path.is_file():
                raise ValueError("Unexpected package input")
            archive.add(path, recursive=False)
    return buf.getvalue()


def preflight():
    if (
        (ROOT / "complete").exists()
        or (ROOT / "campaign.log").exists()
        and (ROOT / "campaign.log").read_text().rstrip().endswith("Campaign complete")
    ):
        raise FileExistsError("Acquisition already complete")
    if digest(peer.LOCAL / "uv-linux") != peer.UV_SHA:
        raise ValueError("Unexpected uv binary")
    files = [Path(p) for p in peer.data_files() if Path(p).name != "manifest.json"]
    for k, row in stage.read(Path("artifacts/next/07-history.json"))["splits"].items():
        if k not in ("train", "selection", "report", "isolated", "sustained"):
            raise ValueError("Wrong histories")
        path = HISTORY / f"{k}.npz"
        if path.is_symlink() or digest(path) != row["sha256"]:
            raise ValueError("Changed historical inputs")
        files.append(path)
    pilot = stage.read(data.PUBLIC / "M-0-audit.json")
    if not pilot["passed"]:
        raise ValueError("M-0 pilot must pass first")
    for key, path in (
        ("schema", m_zero.SCHEMA),
        ("basis", m_zero.BASIS),
        ("code", Path(m_zero.__file__)),
        ("plan", m_zero.PLAN),
        ("reader", Path(data.__file__)),
    ):
        if digest(path) != pilot["checks"][key + "_sha256"]:
            raise ValueError("Changed M-0 audit")
    with FileLock(data.PRIVATE / "fetch.lock", timeout=0):
        files.extend(seed_manifest())
    archive = package()
    print(
        "Preflight:",
        len(files),
        "allowlisted files;",
        sum(p.stat().st_size for p in files),
        "bytes",
        flush=True,
    )
    return archive, files


def remote(conn, cmd, *, blob=None, timeout=90):
    return subprocess.run([*conn, "set -eu\n" + cmd], input=blob, check=True, timeout=timeout)


def upload(conn, files):
    cmd = [
        "rsync",
        "-rtR",
        "--checksum",
        "-e",
        shlex.join(conn[:-1]),
        *map(str, files),
        conn[-1] + ":" + WORK + "/",
    ]
    with subprocess.Popen(cmd) as job:
        start = time.monotonic()
        while job.poll() is None:
            try:
                job.wait(timeout=30)
            except subprocess.TimeoutExpired:
                if time.monotonic() - start > 1800:
                    job.terminate()
                    raise TimeoutError("Review handoff")
                try:
                    remote(
                        conn,
                        f"""cd {WORK}
tail -n 1 {ROOT}/campaign.log
test "$(systemctl show {UNIT} -p SubState --value)" = running""",
                        timeout=20,
                    )
                except (OSError, subprocess.SubprocessError):
                    job.terminate()
                    raise
        if job.returncode:
            raise subprocess.CalledProcessError(job.returncode, ["rsync", "migration"])
    remote(
        conn,
        f"""cd {WORK}
chown -R tokop:tokop artifacts/runs/full/data artifacts/runs/next/history
chown tokop:tokop .cache/MAST-M1/*.zip
runuser -u tokop -- touch {ROOT}/import.ready""",
    )
    print("Controller transfer complete in", round(time.monotonic() - start), "seconds", flush=True)


def deploy(conn, archive, files, deadline):
    remote(
        conn,
        f"""cloud-init status --wait || test $? = 2
if ! id tokop >/dev/null 2>&1; then useradd -r -d /srv/tokop -s /bin/bash tokop; fi
install -d -o tokop -g tokop -m 700 /srv/tokop {WORK}
cd {WORK}
test ! -f {ROOT}/campaign/validation-payload.json
install -d -o tokop -g tokop -m 700 .cache .cache/MAST-M1
runuser -u tokop -- tar xf - --no-same-owner
install -d -o tokop -g tokop -m 700 artifacts/runs/next artifacts/runs/next/history
test "$(df -B1 --output=avail . | tail -1)" -gt 35000000000
command -v git; command -v rsync
df -h .""",
        blob=archive,
        timeout=180,
    )
    subprocess.run(
        [
            "rsync",
            "-rt",
            "-e",
            shlex.join(conn[:-1]),
            str(peer.LOCAL / "uv-linux"),
            conn[-1] + ":/root/tokop-uv",
        ],
        check=True,
        timeout=180,
    )
    duration = int(deadline - time.time())
    if duration < 120:
        raise RuntimeError("No migration budget remaining")
    remote(
        conn,
        f"""echo '{peer.UV_SHA}  /root/tokop-uv' | sha256sum -c -
install -m 755 /root/tokop-uv /usr/local/bin/uv
cd {WORK}
rm -f {ROOT}/import.ready
systemd-run --unit={UNIT} --remain-after-exit --uid=tokop --working-directory={WORK} --setenv=HOME=/srv/tokop --setenv=PYTHONPATH={WORK}/src --setenv=OMP_NUM_THREADS=3 --setenv=OPENBLAS_NUM_THREADS=3 --property=UMask=0077 --property=RuntimeMaxSec={duration} /bin/bash -c 'set -eo pipefail; ( /usr/local/bin/uv sync --locked --no-dev --python 3.12.8 && .venv/bin/python -u scripts/m_acquire.py ) 2>&1 | tee -a {ROOT}/campaign.log'""",
    )
    print("Acquisition service started; importing existing data in parallel", flush=True)
    upload(conn, files)


def reserve():
    ledger = stage.read(RESERVE) if RESERVE.exists() else []
    if any("elapsed" not in row for row in ledger):
        raise RuntimeError("Unreconciled lease: inspect node and accounting")
    used = sum(r["elapsed"] for r in ledger)
    if used + LIMIT > TOTAL:
        raise RuntimeError("Acquisition exceeds aggregate stage budget")
    ledger.append({"start": time.time(), "reserved": LIMIT})
    atomic_json(RESERVE, ledger)
    return ledger


def launch(node):
    archive, files = preflight()
    s = cloud.inspect(node)
    if not s["protected"] or s["public_ips"] or s["state"] not in ("stopped", "archived"):
        raise RuntimeError("Refuse to interrupt a running machine")
    ledger = reserve()
    current = ledger[-1]
    deadline = current["start"] + LIMIT
    started = False
    try:
        cloud.start(node, False, bootstrap=True)
        started = True
        server = cloud.inspect(node)
        conn = cloud.ssh(node, server)
        atomic_json(
            ROOT / "lease.json", {"pid": os.getpid(), "ip": cloud.address(server)["id"], "end": deadline}
        )
        with (ROOT / "guard.log").open("a") as log:
            guard = subprocess.Popen(
                [sys.executable, "-u", __file__, "guard"],
                stdout=log,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                start_new_session=True,
            )
            (ROOT / "guard.pid").write_text(str(guard.pid) + "\n")
        deploy(conn, archive, files, deadline)
        if guard.poll() is not None:
            raise RuntimeError("Controller lost watchdog")
        cloud.watch(conn, hours=(deadline - time.time()) / 3600)
    finally:
        if started:
            cloud.release(node)
        current["elapsed"] = max(0, time.time() - current["start"])
        atomic_json(RESERVE, ledger)
    for name in ("training", "train-payload", "validation-payload"):
        if not (ROOT / "campaign" / f"{name}.json").is_file():
            raise ValueError("Missing summary")
    (ROOT / "complete").write_text(digest(ROOT / "campaign/training.json") + "\n")
    print("Remote payloads complete, GPU released", flush=True)


def main(action):
    node = identity(1)
    ROOT.mkdir(exist_ok=True, parents=True)
    cloud.WORK, cloud.RUNS, cloud.MIRROR, cloud.UNIT = WORK, str(ROOT), ROOT.resolve(), UNIT
    follow.RUNS = str(ROOT)
    if action == "guard":
        follow.guard(node)
    elif action == "check":
        preflight()
    elif action == "status":
        s = cloud.inspect(node)
        print(node["name"], s["state"], "protected:", s["protected"], "IPs:", len(s["public_ips"]))
    else:

        def interrupt(sig, frame):
            raise SystemExit(128 + sig)

        signal.signal(signal.SIGTERM, interrupt)
        with FileLock(ROOT / "controller.lock", timeout=0), (ROOT / "monitor.log").open("a") as log:
            os.dup2(log.fileno(), 1)
            os.dup2(log.fileno(), 2)
            (ROOT / "monitor.pid").write_text(str(os.getpid()) + "\n")
            launch(node)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("launch", "check", "guard", "status"))
    main(parser.parse_args().action)
