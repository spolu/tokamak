"""One HPSS tape GET per worker; no byte-range assumption or filesystem extraction."""

import argparse
import fcntl
import hashlib
import json
import os
import shutil
import subprocess
import tarfile
import time
from pathlib import Path

from e0.manifest import PIN, admission, digest


def atomic(path, data):
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w") as f:
        json.dump(data, f, allow_nan=False, sort_keys=True, indent=2)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def copy(src, dest, expected):
    sha = hashlib.sha256()
    count = 0
    start = last = time.monotonic()
    while part := src.read(4 << 20):
        if count == 0:
            if len(part) < 512:
                raise ValueError(f"Short tape response ({len(part)} bytes): {part[:300]!r}")
            first = tarfile.TarInfo.frombuf(part[:512], "utf-8", "strict")
            print("first member", repr(first.name), first.size, flush=True)
        count += len(part)
        if count > expected:
            raise ValueError("More bytes than listed")
        sha.update(part)
        dest.write(part)
        now = time.monotonic()
        if now - last >= 30 or count == len(part) or count == expected:
            print(
                time.strftime("%FT%TZ", time.gmtime()),
                count,
                expected,
                round(count / 1e6 / (now - start), 2),
                "MB/s",
                flush=True,
            )
            last = now
    if count != expected:
        raise ValueError(f"Truncated download: {count} of {expected}")
    dest.flush()
    os.fsync(dest.fileno())
    return sha.hexdigest()


def check_tar_ending(stream, size):
    """Check the final block of an exact-size capture or block-aligned recovery tail."""
    # Original htar files can have just one zero block. The catalog checks all padding.
    block = tarfile.BLOCKSIZE
    if (
        size < block
        or size % block
        or stream.seek(-block, os.SEEK_END) != size - block
        or stream.read(block) != bytes(block)
    ):
        raise ValueError("Invalid tar ending")


def fetch(row, root):
    sid = row["id"]
    size = row["listed_bytes"]
    with (root / "active.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        path = root / f"{sid}.tar"
        partial = root / f"{sid}.part"
        marker = root / f"{sid}.json"
        if any(f.exists() for f in (path, partial, marker)):
            raise FileExistsError("Inspect existing download before proceeding")
        if shutil.disk_usage(root).free < size + 6_000_000_000:
            raise OSError("Insufficient private scratch")
        start = time.time()
        print(time.ctime(), sid, size, "waiting for HPSS tape", flush=True)
        cmd = [
            "curl",
            "-q",
            "--fail",
            "--silent",
            "--show-error",
            "--proto",
            "=https",
            "--connect-timeout",
            "30",
            "--speed-time",
            "1200",
            "--speed-limit",
            "1024",
            "--max-time",
            "18000",
            "--output",
            "-",
            row["archive"],
        ]
        with partial.open("xb") as f, subprocess.Popen(cmd, stdout=subprocess.PIPE) as p:
            try:
                sha = copy(p.stdout, f, size)
                if p.wait() != 0:
                    raise OSError("Network GET failed")
            finally:
                if p.poll() is None:
                    p.terminate()
        if digest(partial) != sha:
            raise OSError("Local readback hash mismatch")
        with partial.open("rb") as f:
            check_tar_ending(f, size)
        partial.rename(path)
        atomic(
            marker,
            {
                "id": sid,
                "sha256": sha,
                "bytes": size,
                "manifest_sha256": PIN,
                "start": start,
                "elapsed": time.time() - start,
            },
        )
        print(time.ctime(), sid, "download verified", sha, flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("sid")
    p.add_argument("root", type=Path)
    args = p.parse_args()
    fetch(admission(args.sid), args.root)
