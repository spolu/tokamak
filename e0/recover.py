"""Recover a pilot archive with one overlap-checked GET or a verified, staged tail."""

import argparse
import fcntl
import hashlib
import os
import shutil
import tarfile
import time
from pathlib import Path

import requests

from e0.fetch import atomic
from e0.manifest import PIN, admission, digest

CHUNK = 4 << 20
OVERLAP = 2 * CHUNK


def response_start(response, offset, total):
    if response.headers.get("Content-Encoding", "identity").lower() != "identity":
        raise ValueError("Unexpected HTTP compression")
    if response.status_code == 206:
        if response.headers.get("Content-Range") != f"bytes {offset}-{total - 1}/{total}":
            raise ValueError("Unverified Content-Range")
        pos = offset
    elif response.status_code == 200 and "Content-Range" not in response.headers:
        pos = 0  # Range ignored: verify the entire existing prefix in this same request.
    else:
        raise ValueError(f"Unsupported response: {response.status_code}")
    if int(response.headers.get("Content-Length", total - pos)) != total - pos:
        raise ValueError("Incorrect HTTP length")
    return pos


def hash_region(fd, start, end, *hashes):
    while start < end:
        chunk = os.pread(fd, min(end - start, CHUNK), start)
        if not chunk:
            raise OSError("Short readback")
        for h in hashes:
            h.update(chunk)
        start += len(chunk)


def append(f, chunks, pos, previous, total):
    if not (0 <= pos < previous < total and f.seek(0, 2) == previous):
        raise ValueError("Invalid recovery boundary")
    h = hashlib.sha256()
    begin = pos
    start = last = time.monotonic()
    for chunk in chunks:
        if pos + len(chunk) > total:
            raise ValueError("Excess response bytes")
        match = min(max(previous - pos, 0), len(chunk))
        if match and os.pread(f.fileno(), match, pos) != chunk[:match]:
            if pos == 0 and chunk.lstrip().lower().startswith((b"<!doctype", b"<html")):
                raise ValueError(f"Gateway returned HTML, not archive data: {chunk[:400]!r}")
            raise ValueError("Existing prefix differs from network response")
        if match < len(chunk):
            f.write(chunk[match:])
        h.update(chunk)
        pos += len(chunk)
        now = time.monotonic()
        if now - last >= 30 or pos - begin == len(chunk) or pos == total:
            print(
                time.strftime("%FT%TZ", time.gmtime()),
                pos,
                total,
                round((pos - begin) / 1e6 / max(now - start, 1e-6), 2),
                "MB/s",
                flush=True,
            )
            last = now
    f.flush()
    os.fsync(f.fileno())
    if pos != total:
        raise ValueError(f"Truncated recovery: {pos} of {total}")
    return h.digest()


def tail_offset(previous):
    if previous <= OVERLAP:
        raise ValueError("Not enough saved data for overlap")
    return (previous - OVERLAP) // 512 * 512


def append_http(f, url, offset, previous, total, require_range):
    headers = {"Accept-Encoding": "identity", "Range": f"bytes={offset}-"}
    with requests.get(
        url,
        headers=headers,
        stream=True,
        allow_redirects=False,
        timeout=(30, 1200),
    ) as r:
        print(
            "status",
            r.status_code,
            "range",
            r.headers.get("Content-Range"),
            "length",
            r.headers.get("Content-Length"),
            "type",
            r.headers.get("Content-Type"),
            flush=True,
        )
        pos = response_start(r, offset, total)
        if require_range and r.status_code != 206:
            raise ValueError("Server ignored Range; refusing replay")
        received = append(f, r.iter_content(chunk_size=CHUNK), pos, previous, total)
    return pos, received


def append_staged(f, path, sha256, offset, previous, total):
    """Validate the sender's complete suffix before extending the private partial."""
    if path.is_symlink() or not path.is_file():
        raise ValueError("Expected a regular staged file")
    with path.open("rb") as src:
        info = os.fstat(src.fileno())
        if os.path.samestat(info, os.fstat(f.fileno())) or info.st_size != total - offset:
            raise ValueError("Wrong staged tail or length")
        src.seek(-1024, os.SEEK_END)
        if src.read() != bytes(1024):
            raise ValueError("Invalid staged tar ending")
        src.seek(0)
        if hashlib.file_digest(src, "sha256").hexdigest() != sha256:
            raise ValueError("Staged tail checksum mismatch")
        src.seek(0)
        received = append(f, iter(lambda: src.read(CHUNK), b""), offset, previous, total)
        if received.hex() != sha256:
            raise OSError("Staged tail changed during recovery")
        return received


def recover(sid, root, previous, prefix_sha256, *, staged_tail=None, require_range=False):
    if staged_tail is not None and require_range:
        raise ValueError("Choose one recovery source")
    row = admission(sid)
    total = row["listed_bytes"]
    partial = root / f"{sid}.part"
    marker = root / f"{sid}.json"
    path = root / f"{sid}.tar"
    with (root / "active.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (
            partial.is_symlink()
            or marker.exists()
            or path.exists()
            or not OVERLAP < previous < total
            or partial.stat().st_size != previous
        ):
            raise ValueError("Inspect capture before recovery")
        if shutil.disk_usage(root).free < total - previous + 6_000_000_000:
            raise OSError("Insufficient scratch")
        offset = tail_offset(previous)
        start = time.time()
        print(time.ctime(), sid, total, "recovery; previous bytes", previous, flush=True)
        if digest(partial) != prefix_sha256:
            raise OSError("Partial changed since inspection")
        with partial.open("r+b") as f:
            first = tarfile.TarInfo.frombuf(f.read(512), "utf-8", "strict")
            if first.name != f"gkeyll_tcv_miller_scan_{sid}":
                raise ValueError("Wrong archive prefix")
            source = {}
            if staged_tail is not None:
                tail_path, sha256 = staged_tail
                pos = offset
                received = append_staged(f, Path(tail_path), sha256, offset, previous, total)
                source["staged_tail_sha256"] = sha256
            else:
                pos, received = append_http(f, row["archive"], offset, previous, total, require_range)
            whole = hashlib.sha256()
            # Read each byte once, checking both digests across the shared overlap.
            hash_region(f.fileno(), 0, pos, whole)
            readback = hashlib.sha256()
            hash_region(f.fileno(), pos, previous, whole, readback)
            if whole.hexdigest() != prefix_sha256:
                raise OSError("Changed prefix")
            hash_region(f.fileno(), previous, total, whole, readback)
            if readback.digest() != received:
                raise OSError("Changed recovery bytes")
            f.seek(-1024, 2)
            if any(f.read()) or f.tell() != total:
                raise ValueError("Invalid tar ending")
        partial.rename(path)
        atomic(
            marker,
            {
                "id": sid,
                "sha256": whole.hexdigest(),
                "bytes": total,
                "manifest_sha256": PIN,
                "start": start,
                "elapsed": time.time() - start,
                "recovery": {
                    "previous_bytes": previous,
                    "inspected_prefix_sha256": prefix_sha256,
                    "verified_response_start": pos,
                    **source,
                },
            },
        )
        print(time.ctime(), sid, "download verified", whole.hexdigest(), flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("sid")
    p.add_argument("root", type=Path)
    p.add_argument("previous", type=int)
    p.add_argument("prefix_sha256", help="SHA-256 recorded at inspection, before recovery")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument(
        "--require-range", action="store_true", help="Refuse HTTP 200 without replaying it"
    )
    mode.add_argument(
        "--staged-tail",
        nargs=2,
        metavar=("FILE", "SHA256"),
        help="Offline: use a staged suffix with overlap",
    )
    args = p.parse_args()
    recover(
        args.sid,
        args.root,
        args.previous,
        args.prefix_sha256,
        staged_tail=args.staged_tail,
        require_range=args.require_range,
    )
