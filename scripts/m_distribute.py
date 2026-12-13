"""M-1 only. Serve a fixed payload on the isolated private network, never raw shot stores."""

import ipaddress
import json
import re
import shlex
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import m_profile as p
import m_shard
import scw_m as stage
import scw_m_profile as profile
from scw_m import WORK, remote

PRIVATE = ipaddress.ip_network("10.72.13.0/24")
KEY = "/run/tokop-m-transfer"
AUTH = "/srv/tokop/.ssh/authorized_keys"
SPLITS = ("train", "selection", "report", "isolated", "sustained")
DATA = Path("artifacts/runs/full/data")
HISTORY = Path("artifacts/runs/next/history")


def data_files():
    return [
        *(
            DATA / name
            for name in ("manifest.json", "train.npz", "val.npz", "isolated.npz", "sustained.npz")
        ),
        *(HISTORY / (k + ".npz") for k in SPLITS),
        *(p.b.PAYLOAD / ("train" if k == "train" else "validation") / (k + ".npz") for k in SPLITS),
        p.b.PAYLOAD / "train/stats.npz",
        *p.SUMMARIES,
    ]


def bootstrap():
    paths = [
        *p.FILES,
        *m_shard.FILES,
        Path("pyproject.toml"),
        Path(".python-version"),
        *(p.CERT / (k + ".json") for k in profile.CERTS),
        p.ROOT / "campaign.json",
        p.ROOT / "profile.json",
    ]
    checks = "\n".join(f"{p.digest(f)}  {f}" for f in paths)
    return profile.bundle(paths), checks


def private_ip(index, conn):
    home = stage.LOCAL
    nic = p.b.read(home / f"m{index}" / "private-nic.json")
    net = p.b.read(home / "m1/private-network.json")
    vpc_id = p.b.read(home / "m1/vpc.json")["id"]
    vpc = json.loads(
        subprocess.check_output(
            ["scw", "vpc", "vpc", "get", vpc_id, "region=fr-par", "-o", "json"], timeout=30
        )
    )
    members = json.loads(
        subprocess.check_output(
            [
                "scw",
                "instance",
                "private-network-interface",
                "list",
                "private-network-ids.0=" + net["id"],
                "zone=fr-par-2",
                "-o",
                "json",
            ],
            timeout=30,
        )
    )
    expected = {p.b.read(home / f"m{i}/node.json")["server"] for i in range(1, 5)}
    if len(members) != 4 or {x["server_id"] for x in members} != expected:
        raise ValueError("Check private network membership")
    node = p.b.read(home / f"m{index}" / "node.json")
    if (
        nic["server_id"] != node["server"]
        or nic["private_network_id"] != net["id"]
        or net["vpc_id"] != vpc["id"]
        or net["default_route_propagation_enabled"]
        or vpc["private_network_count"] != 1
        or vpc["is_default"]
        or vpc["transitivity_enabled"]
        or nic["tags"] != ["tokop-m"]
    ):
        raise ValueError("Wrong network")
    for _ in range(10):
        interfaces = json.loads(subprocess.check_output([*conn, "ip -j address"], timeout=20))
        found = [
            a["local"]
            for item in interfaces
            if item.get("address") == nic["mac_address"]
            for a in item["addr_info"]
            if a["family"] == "inet" and ipaddress.ip_address(a["local"]) in PRIVATE
        ]
        if len(found) == 1:
            return found[0]
        time.sleep(2)
    raise RuntimeError("No matching private NIC address")


def prepare(index, conn):
    payload, checks = bootstrap()
    remote(
        conn,
        f"""cloud-init status --wait || test $? = 2
if ! id tokop >/dev/null 2>&1; then useradd -r -d /srv/tokop -s /bin/bash tokop; fi
install -d -o tokop -g tokop -m 700 /srv/tokop {WORK}
cd {WORK}
test ! -e {p.BASE}/training/plan.json
test "$(df -B1 --output=avail . | tail -1)" -gt 25000000000
runuser -u tokop -- tar xf - --no-same-owner
sha256sum --quiet -c <<'CHECKS'
{checks}
CHECKS
command -v rsync
command -v ssh
""",
        blob=payload,
        timeout=140,
    )
    if index != 1:
        tool = stage.peer.LOCAL / "uv-linux"
        if p.digest(tool) != stage.peer.UV_SHA:
            raise ValueError("Unexpected uv")
        subprocess.run(
            ["rsync", "-rt", "-e", shlex.join(conn[:-1]), str(tool), conn[-1] + ":/root/tokop-uv"],
            check=True,
            timeout=120,
        )
        remote(
            conn,
            f"""echo '{stage.peer.UV_SHA}  /root/tokop-uv' | sha256sum -c -
install -m 755 /root/tokop-uv /usr/local/bin/uv
cd {WORK}
test ! -e {p.b.PAYLOAD}
test ! -e {KEY}
umask 077
ssh-keygen -q -t ed25519 -N '' -C transfer -f {KEY}
runuser -u tokop -- env HOME=/srv/tokop /usr/local/bin/uv sync --quiet --locked --no-dev --python 3.12.8
""",
            timeout=240,
        )
    return private_ip(index, conn)


def pubkey(line):
    if not re.fullmatch(r"ssh-ed25519 [A-Za-z0-9+/]{68}={0,2}(?: transfer)?", line):
        raise ValueError("Unexpected key")
    return " ".join(line.split()[:2])


def rule(addr, key):
    ip = ipaddress.ip_address(addr)
    if ip not in PRIVATE:
        raise ValueError("Not a private interface")
    files = shlex.join([str(path) for path in data_files()])
    return f'restrict,from="{ip}",command="cd {WORK} && exec /usr/bin/tar -cf - {files}" {pubkey(key)}'


def distribute(connections, addresses):
    if (
        connections.keys() != addresses.keys()
        or 1 not in connections
        or len(set(addresses.values())) != len(addresses)
    ):
        raise ValueError("Ambiguous peers")
    src = connections[1]
    peers = [i for i in connections if i != 1]
    if not peers:
        return
    alias, algo, key = (stage.LOCAL / "m1/known_hosts").read_text().strip().split()
    if alias != "tokop-h100-m1" or ipaddress.ip_address(addresses[1]) not in PRIVATE:
        raise ValueError("Unexpected source")
    hostkey = pubkey(algo + " " + key)
    rules = []
    for i in peers:
        public = subprocess.check_output(
            [*connections[i], f"head -1 {KEY}.pub"], timeout=20, text=True
        ).strip()
        rules.append(rule(addresses[i], public))
    # No forwarding, shell or client-specified command. The only output is the fixed archive.
    remote(
        src,
        f"""test ! -e {AUTH}
install -d -o tokop -g tokop -m 700 /srv/tokop/.ssh
runuser -u tokop -- sh -c 'umask 077; set -C; tee {AUTH} >/dev/null'
""",
        blob=("\n".join(rules) + "\n").encode(),
    )

    def pull(i):
        addr = addresses[1]
        remote(
            connections[i],
            f"""set -o pipefail
cd {WORK}
umask 077
trap 'rm -f {KEY} {KEY}.pub {KEY}.hosts' EXIT
echo '{addr} {hostkey}' >{KEY}.hosts
ssh -T -o BatchMode=yes -o ConnectTimeout=10 -o IdentitiesOnly=yes -o ForwardAgent=no -o StrictHostKeyChecking=yes -o UserKnownHostsFile={KEY}.hosts -i {KEY} tokop@{addr} |
runuser -u tokop -- tar xf - --no-same-owner
test -s {p.b.PAYLOAD}/train/train.npz
test -s {p.b.PAYLOAD}/validation/report.npz
""",
            timeout=240,
        )
        print("Transferred directly to M node", i, flush=True)

    try:
        with ThreadPoolExecutor(max_workers=len(peers)) as pool:
            list(pool.map(pull, peers))
    finally:
        remote(src, f"rm -f {AUTH}")
