"""Relay verified past-only fits into the original runner's normal resume path, never via public storage."""

import fcntl
import json
import os
import re
import shlex
import subprocess
import time

import scw_followup as follow
import scw_h100 as cloud
from scw_peer import PEER, ROOT, sha

REMOTE = follow.WORK + "/" + follow.RUNS
FILES = ("scores.json", "curve.json", "best.pt", "latest.pt", "pred.npy")


def read(path):
    return json.loads(path.read_text())


def expected(spec):
    plan = spec["plan"]
    if plan["stages"]["past"] != ["pastlocal", "pastfno12", "pastwide24"] or plan["seeds"] != list(
        range(17, 27)
    ):
        raise ValueError("Unexpected peer stage")
    return [f"{k}-{s}" for s in plan["seeds"] for k in plan["stages"]["past"]]


def check_fit(path):
    row = read(path / "scores.json")
    hashes = {}
    for name in FILES:
        file = path / name
        if not file.is_file() or file.is_symlink():
            raise ValueError(f"Bad fit artifact: {file}")
        hashes[name] = sha(file)
    if hashes["best.pt"] != row["checkpoint_sha256"] or hashes["pred.npy"] != row["prediction_sha256"]:
        raise ValueError(f"{path}: changed fit")
    return hashes


def check_ledger(ledger, keys):
    if set(ledger) != {"setup", *keys} or not 0 < sum(ledger.values()) < 12 * 3600:
        raise ValueError("Unexpected stage ledger")
    if not all(0 < ledger[k] < 2 * 3600 for k in keys):
        raise ValueError("Unexpected fit accounting")


def command(conn, script):
    subprocess.run(
        [*conn, f"cd {REMOTE} && runuser -u tokop -- /bin/bash -se"],
        check=True,
        text=True,
        input="set -euo pipefail\numask 077\n" + script,
        timeout=60,
    )


def guard(conn, fingerprint):
    # Fail closed if A unexpectedly ends before the peer is done. Allow the primary
    # controller to collect A and release compute, not train a second past-only copy.
    command(
        conn,
        f"""echo '{fingerprint}  campaign/campaign.json' | sha256sum -c -
mkdir -p incoming
test ! -e campaign/budget-past.json
if grep -qx 'Stage finished A' campaign.log; then exit 1; fi
""",
    )
    unit = follow.UNIT
    script = f"""set -eu
test "$(systemctl show {unit} -p SubState --value)" = running
id=$(systemctl show {unit} -p InvocationID --value)
test -n "$id"
if ! systemctl is-active --quiet tokop-peer-boundary; then
systemd-run --expand-environment=no --unit=tokop-peer-boundary --working-directory={REMOTE} --setenv=EXPECTED="$id" --property=RuntimeMaxSec=21600 /bin/bash -ec '
while [ ! -f incoming/complete ]; do
  if grep -qx "Stage finished A" campaign.log; then
    if [ "$(systemctl show {unit} -p InvocationID --value)" = "$EXPECTED" ] && [ ! -f incoming/complete ]; then
      systemctl stop {unit}
    fi
    exit 0
  fi
  sleep 1
done'
fi
"""
    subprocess.run([*conn, "bash -se"], input=script, text=True, check=True, timeout=30)


def transfer(conn, paths, target):
    subprocess.run(
        [
            "rsync",
            "-rt",
            "--checksum",
            "-e",
            shlex.join(conn[:-1]),
            "--rsync-path=runuser -u tokop -- rsync",
            *map(str, paths),
            f"{conn[-1]}:{REMOTE}/incoming/{target}",
        ],
        check=True,
        timeout=180,
    )


def install(conn, key):
    path = PEER / "campaign" / key
    hashes = check_fit(path)
    transfer(conn, [path / name for name in FILES], key + "/")
    verify = "\n".join(f"{h}  {n}" for n, h in hashes.items())
    command(
        conn,
        f"""verify() {{
( cd "$1"; sha256sum --quiet -c - <<'CHECK'
{verify}
CHECK
)
}}
verify incoming/{key}
if [ -e campaign/{key} ]; then
    verify campaign/{key}
else
    test ! -e campaign/budget-past.json
    mv -T incoming/{key} campaign/{key}
fi
""",
    )
    # Seed the local mirror only after the remote commit so its own hash check
    # does not need to download the same prediction file a second time.
    dst = ROOT / "campaign" / key
    dst.mkdir(exist_ok=True)
    for name in FILES:
        try:
            os.link(path / name, dst / name)
        except FileExistsError:
            if sha(dst / name) != hashes[name]:
                raise ValueError(f"{key}: mirror changed during handoff")


def finalize(conn, keys):
    src = PEER / "campaign/budget-past.json"
    check_ledger(read(src), keys)
    ledger = sha(src)
    transfer(conn, [src], "")
    command(
        conn,
        f"""echo '{ledger}  incoming/budget-past.json' | sha256sum -c -
for k in {" ".join(keys)}; do test -s campaign/$k/scores.json; done
if [ -e campaign/budget-past.json ]; then
    echo '{ledger}  campaign/budget-past.json' | sha256sum -c -
else
    mv incoming/budget-past.json campaign/budget-past.json
fi
echo {ledger} > incoming/complete
""",
    )
    print("Past ledger imported. All peer fits available for verified reuse.", flush=True)


def run():
    campaign = ROOT / "campaign/campaign.json"
    fingerprint = sha(campaign)
    if sha(PEER / "campaign/campaign.json") != fingerprint:
        raise ValueError("Campaign mismatch")
    keys = expected(read(campaign))
    node = read(cloud.LOCAL / "node.json")
    server = cloud.inspect(node)
    if cloud.address(server)["id"] != read(ROOT / "lease.json")["ip"]:
        raise RuntimeError("Not the training lease")
    conn = cloud.ssh(node, server)
    state = PEER / "imported.json"
    imported = set(read(state) if state.exists() else [])
    if not imported <= set(keys):
        raise ValueError("Unknown fit in handoff")
    guard(conn, fingerprint)
    deadline = read(PEER / "lease.json")["end"]
    failures = 0
    while time.time() < deadline:
        verified = set(
            re.findall(
                r"^Verified ([a-z0-9]+-[0-9]+);", (PEER / "monitor.log").read_text(), flags=re.MULTILINE
            )
        )
        try:
            for key in keys:
                if key not in imported and key in verified:
                    install(conn, key)
                    imported.add(key)
                    tmp = state.with_suffix(".tmp")
                    tmp.write_text(json.dumps(sorted(imported)))
                    tmp.replace(state)
                    print(time.strftime("%FT%T%z"), "Imported", key, len(imported), flush=True)
            if (
                len(imported) == len(keys)
                and "Stage finished past" in (PEER / "campaign.log").read_text().splitlines()
            ):
                finalize(conn, keys)
                return
            failures = 0
        except subprocess.SubprocessError as e:
            failures += 1
            print("Transfer retry", failures, e, flush=True)
            if failures >= 6:
                raise
        time.sleep(20)
    raise RuntimeError("Peer deadline")


if __name__ == "__main__":
    os.umask(0o077)
    with (PEER / "relay.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run()
