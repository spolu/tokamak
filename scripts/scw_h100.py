"""Local controller for the existing Paris GPU. Never create or delete a server or disk."""

import argparse
import base64
import hashlib
import ipaddress
import json
import os
import shlex
import signal
import subprocess
import time
from pathlib import Path

LOCAL = Path(__file__).resolve().parents[1] / ".cache/scw"
ZONE = "fr-par-2"
TAG = "tokop-ephemeral"
WORK = "/srv/tokop/tokop-h100"
RUNS = "artifacts/runs/full"
MIRROR = LOCAL.parents[1] / RUNS
UNIT = "tokop-campaign"


def scw(resource, action, *args):
    cmd = ["scw", "instance", resource, action, *args, f"zone={ZONE}", "-o", "json"]
    result = subprocess.run(cmd, check=True, text=True, stdout=subprocess.PIPE, timeout=420)
    return json.loads(result.stdout) if result.stdout.strip() else {}


def inspect(node):
    server = scw("server", "get", node["server"])
    if (
        server["id"] != node["server"]
        or server["name"]
        not in {"tokop-h100", "tokop-h100-past", *(f"tokop-h100-m{i}" for i in range(1, 5))}
        or server["name"] != node.get("name", "tokop-h100")
        or server["commercial_type"] != "H100-1-80G"
        or server["zone"] != ZONE
        or server["security_group"]["id"] != node["group"]
        or not any(v["id"] == node["volume"] and v["volume_type"] == "sbs_5k" for v in server["Volumes"])
    ):
        raise RuntimeError("Unexpected server, security group or persistent volume")
    return server


def address(server):
    ips = server["public_ips"]
    if len(ips) != 1 or ips[0]["tags"] != [TAG]:
        raise RuntimeError("Expected one dedicated temporary IPv4")
    return ips[0]


def allow_client(node):
    group = scw("security-group", "get", node["group"])
    if (
        group["name"] != "tokop-h100-ssh"
        or group["project_default"]
        or group["inbound_default_action"] != "drop"
        or len(group["rules"]) != 1
    ):
        raise RuntimeError("Unexpected SSH group; inspect it first")
    ip = subprocess.check_output(
        ["curl", "-4fsS", "--max-time", "8", "https://checkip.amazonaws.com"], text=True
    )
    source = f"{ipaddress.IPv4Address(ip.strip())}/32"
    rule = group["rules"][0]
    if (
        rule["destination_ports"] != {"start": 22, "end": 22}
        or rule["protocol"] != "tcp"
        or rule["action"] != "accept"
    ):
        raise RuntimeError("Unexpected SSH rule")
    if rule["source_ip_range"] != source:
        scw(
            "security-group",
            "set-rules",
            node["group"],
            "rules.0.protocol=tcp",
            "rules.0.direction=inbound",
            "rules.0.action=accept",
            f"rules.0.source-ip-range={source}",
            "rules.0.destination-ports.start=22",
            "rules.0.destination-ports.end=22",
        )


def ssh(node, server, *, tty=False):
    return [
        "ssh",
        "-t" if tty else "-T",
        "-o",
        "ForwardAgent=no",
        "-o",
        "BatchMode=yes",
        "-o",
        "StrictHostKeyChecking=yes",
        "-o",
        f"HostKeyAlias={node['alias']}",
        "-o",
        f"UserKnownHostsFile={LOCAL / 'known_hosts'}",
        "-o",
        "ConnectTimeout=6",
        "-o",
        "ServerAliveInterval=20",
        "-o",
        "ServerAliveCountMax=3",
        "-i",
        str(Path.home() / ".ssh/id_ed25519"),
        "-o",
        "IdentitiesOnly=yes",
        "root@" + address(server)["address"],
    ]


def stop(node):
    sid = node["server"]
    s = inspect(node)
    if s["state"] in ("starting", "stopping"):
        scw("server", "wait", sid, "timeout=5m")
        s = inspect(node)
    if s["state"] not in ("stopped", "archived"):
        if s["protected"]:
            scw("server", "update", sid, "protected=false")
        scw("server", "stop", sid, "--wait")
    s = inspect(node)
    if s["state"] not in ("stopped", "archived"):
        raise RuntimeError(f"Check billing: GPU is still {s['state']}")
    if s["public_ips"]:
        ip = address(s)
        scw("ip", "detach", ip["id"])
        detached = scw("ip", "get", ip["id"])["ip"]
        if detached["server"] is not None or detached["tags"] != [TAG]:
            raise RuntimeError(f"Inspect IP {ip['id']} before releasing it")
        scw("ip", "delete", ip["id"])
    scw("server", "update", sid, "protected=true")
    s = inspect(node)
    if not s["protected"] or s["public_ips"] or s["state"] not in ("stopped", "archived"):
        raise RuntimeError("Check cloud resources; expected archived GPU, no IP and protection on")
    print("GPU stopped; no public IP. Persistent disk retained.", flush=True)


def release(node):
    # A transient API/network error must not strand a running GPU.
    for attempt in range(20):
        try:
            stop(node)
            return
        except (OSError, subprocess.SubprocessError) as error:
            print("Stop failed, retrying:", error, flush=True)
            if attempt == 19:
                raise
            time.sleep(min(60, 5 * (attempt + 1)))


def mirror(conn, retrieved):
    """Stream small progress files. Only copy large files once their fit is committed."""

    def pull(name, dest, *opts):
        subprocess.run(
            [
                "rsync",
                "-rt",
                "-e",
                shlex.join(conn[:-1]),
                *opts,
                f"{conn[-1]}:{WORK}/{RUNS}/{name}",
                str(dest),
            ],
            check=True,
            timeout=180,
        )

    pull("campaign.log", MIRROR)
    pull("campaign", MIRROR, "--exclude=*.tmp", "--exclude=*.pt", "--exclude=*.npy", "--exclude=*.lock")
    for path in sorted((MIRROR / "campaign").glob("*/scores.json")):
        name = path.parent.name
        if name in retrieved:
            continue
        meta = json.loads(path.read_text())
        pull(f"campaign/{name}", MIRROR / "campaign", "--exclude=*.tmp")
        for filename, key in [("best.pt", "checkpoint_sha256"), ("pred.npy", "prediction_sha256")]:
            with (path.parent / filename).open("rb") as f:
                if hashlib.file_digest(f, "sha256").hexdigest() != meta[key]:
                    raise RuntimeError(f"Bad local copy: {name}/{filename}")
        retrieved.add(name)
        print(f"Verified {name}; {len(retrieved)} fits copied", flush=True)


def watch(conn, *, hours=11.5):
    """Poll a detached service. No cloud credentials on the GPU host."""
    begin = progress = time.monotonic()
    size = None
    retrieved = set()
    failures = 0
    poll = (
        f"set -e; cd {WORK}/{RUNS}; systemctl show {UNIT} -p SubState --value; "
        "df -B1 --output=avail . | tail -1; stat -c %s campaign.log; "
        "timeout 15 nvidia-smi --query-gpu=utilization.gpu,memory.used,temperature.gpu "
        "--format=csv,noheader"
    )
    while time.monotonic() - begin < hours * 3600:
        time.sleep(30)
        try:
            output = subprocess.check_output([*conn, poll], text=True, timeout=45)
            state, free, length, gpu = output.strip().splitlines()
            print(time.strftime("%FT%T%z"), state, gpu, f"{int(free) / 1e9:.1f} GB free", flush=True)
            if int(free) < 4_000_000_000:
                raise RuntimeError("Low space on persistent disk")
            if length != size:
                size, progress = length, time.monotonic()
            elif time.monotonic() - progress > 600:
                raise RuntimeError("No progress for 10 minutes")
            mirror(conn, retrieved)
            failures = 0
        except (OSError, subprocess.SubprocessError) as error:
            failures += 1
            print(f"Monitoring error {failures}/6:", error, flush=True)
            if failures >= 6:
                raise
            continue
        if state == "exited":
            if not (MIRROR / "campaign.log").read_text().rstrip().endswith("Campaign complete"):
                raise RuntimeError("Service exited without completion marker")
            print("Campaign and retrieval complete", flush=True)
            return
        if state != "running":
            raise RuntimeError(f"Campaign state: {state}; inspect campaign.log")
    raise TimeoutError("Controller deadline reached")


def campaign(conn):
    MIRROR.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            *conn,
            (
                f"systemd-run --unit={UNIT} --remain-after-exit --uid=tokop --working-directory={WORK} "
                "--setenv=HOME=/srv/tokop --property=UMask=0077 --property=RuntimeMaxSec=41400 "
                "/bin/bash scripts/h100.sh"
            ),
        ],
        check=True,
        timeout=45,
    )
    watch(conn)


def pin_host(node, server):
    """Match the public key to the instance fingerprint from Scaleway, not first SSH contact."""
    data = scw("user-data", "list", node["server"])
    fingerprints = next((e["value"] for e in data if e["key"] == "ssh-host-fingerprints"), "")
    known = {line.split()[1] for line in fingerprints.splitlines() if line.endswith("(ED25519)")}
    if not known:
        return False
    ip = str(ipaddress.IPv4Address(address(server)["address"]))
    scan = subprocess.run(
        ["ssh-keyscan", "-T", "4", "-t", "ed25519", ip],
        check=False,
        text=True,
        capture_output=True,
        timeout=10,
    )
    rows = [s.split() for s in scan.stdout.splitlines() if s.strip() and not s.lstrip().startswith("#")]
    if scan.returncode != 0 or not rows:
        return False
    if len(rows) != 1 or len(rows[0]) != 3:
        raise RuntimeError("Unexpected number or format of server keys")
    host, algo, public = rows[0]
    sha = hashlib.sha256(base64.b64decode(public, validate=True)).digest()
    fingerprint = "SHA256:" + base64.b64encode(sha).decode().rstrip("=")
    if host != ip or algo != "ssh-ed25519" or known != {fingerprint}:
        raise RuntimeError("Host key differs from the Scaleway instance fingerprint")
    with (LOCAL / "known_hosts").open("x") as f:
        f.write(f"{node['alias']} {algo} {public}\n")
    print("Pinned", node["alias"], fingerprint, flush=True)
    return True


def start(node, run, *, bootstrap=False):
    s = inspect(node)
    if s["state"] not in ("stopped", "archived") or s["public_ips"]:
        raise RuntimeError(
            "Expected an archived instance without an IP; refusing to interrupt existing work"
        )
    if not bootstrap and not (LOCAL / "known_hosts").is_file():
        raise RuntimeError("Missing pinned host key")
    allow_client(node)
    keep = False
    try:
        scw("server", "update", s["id"], "protected=false", "dynamic-ip-required=false")
        scw("ip", "create", "type=routed_ipv4", f"server={s['id']}", f"tags.0={TAG}")
        address(inspect(node))
        scw("server", "start", s["id"], "--wait")
        s = inspect(node)
        if s["state"] != "running":
            raise RuntimeError("GPU did not start")
        conn = ssh(node, s)
        for _ in range(36):
            if bootstrap and not (LOCAL / "known_hosts").exists() and not pin_host(node, s):
                time.sleep(5)
                continue
            probe = (
                "nvidia-smi -L"
                if bootstrap
                else f"cd {WORK} && test -x .venv/bin/python && nvidia-smi -L"
            )
            ready = subprocess.run(
                [*conn, probe],
                check=False,
                stderr=subprocess.DEVNULL,
            )
            if ready.returncode == 0:
                break
            time.sleep(5)
        else:
            raise RuntimeError("Cannot verify SSH, H100 and persistent environment")
        if run:
            campaign(conn)
        else:
            keep = True
            print("GPU running and billable. Use 'stop' when done.")
    finally:
        if not keep:
            release(node)


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("status", "start", "shell", "stop", "run"))
    args = parser.parse_args()
    node = json.loads((LOCAL / "node.json").read_text())
    if args.action == "status":
        s = inspect(node)
        print(s["name"], s["id"], s["state"], "protected:", s["protected"], "IPs:", len(s["public_ips"]))
    elif args.action == "stop":
        release(node)
    elif args.action == "shell":
        subprocess.run(
            [*ssh(node, inspect(node), tty=True), f"cd {WORK} && runuser -u tokop -- bash -i"],
            check=True,
        )
    else:

        def interrupt(signum, frame):
            raise SystemExit(128 + signum)

        signal.signal(signal.SIGTERM, interrupt)
        signal.signal(signal.SIGHUP, interrupt)
        start(node, args.action == "run")


if __name__ == "__main__":
    main()
