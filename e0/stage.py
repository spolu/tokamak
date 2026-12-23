"""Verify a pinned, private object and stage only bytes not already on disk.

A supplied prefix stays read-only. Read the entire object, verify both prefix and
sender digests, then read the local components back in order. Never log URLs.
"""

import hashlib
import os
import re
import shutil
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urlsplit

import requests

from e0.fetch import atomic
from e0.manifest import PIN, admission

CHUNK = 32 << 20
LOCAL = threading.local()


def fetch_range(url, etag, offset, end, size):
    if not hasattr(LOCAL, "client"):
        LOCAL.client = requests.Session()
        LOCAL.client.trust_env = False
    headers = {
        "If-Match": etag,
        "Accept-Encoding": "identity",
        "Range": f"bytes={offset}-{end - 1}",
    }
    for i in range(5):
        reason = "transport"
        try:
            with LOCAL.client.get(
                url, headers=headers, allow_redirects=False, stream=True, timeout=(15, 75)
            ) as response:
                code = response.status_code
                reason = f"HTTP {code}"
                if code == 206:
                    h = response.headers
                    if (
                        h.get("Content-Range") != f"bytes {offset}-{end - 1}/{size}"
                        or h.get("Content-Length") != str(end - offset)
                        or h.get("ETag") != etag
                        or h.get("Content-Encoding", "identity").lower() != "identity"
                    ):
                        raise ValueError("Wrong range, encoding, length or ETag")
                    body = response.content
                    if len(body) == end - offset:
                        return body
                    reason = "short read"
                elif code not in (408, 429, 500, 502, 503, 504):
                    raise ValueError(f"Object read failed: {reason}")
        except requests.exceptions.SSLError:
            raise ValueError("TLS failure") from None
        except requests.RequestException:
            pass
        if i < 4:
            print("retry range", offset, reason, flush=True)
            time.sleep(2**i)
    raise OSError(f"Object read failed at {offset}: {reason}")


def ranges(url, etag, size, jobs=6):
    """Bound in-flight bytes, hashing and writing in original offset order."""
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        pending = deque()
        for start in range(0, size, CHUNK):
            end = min(start + CHUNK, size)
            pending.append(pool.submit(fetch_range, url, etag, start, end, size))
            if len(pending) >= 2 * jobs:
                yield pending.popleft().result()
        while pending:
            yield pending.popleft().result()


def readback(paths):
    h = hashlib.sha256()
    for p in paths:
        with p.open("rb") as f:
            hashlib.file_digest(f, lambda: h)
    return h.hexdigest()


def stage(
    root,
    row,
    url,
    etag,
    sha256,
    *,
    prefix=None,
    saved=0,
    prefix_sha256=None,
    review=None,
    validation=False,
    tier=None,
):
    sid, size = row["id"], row["listed_bytes"]
    if review is None:
        if tier is not None:
            raise ValueError("Training increments require reviewed pilot evidence")
        if validation:
            raise ValueError("Validation requires reviewed pilot evidence")
        admitted = admission(sid)
    else:
        from e0.train32 import authorize

        admitted = authorize(sid, *review, validation=validation, tier=tier)
    u = urlsplit(url)
    if (
        row != admitted
        or row["geometry_role"] != ("select" if validation else "fit")
        or u.scheme != "https"
        or not re.fullmatch(r"[a-z0-9-]+\.s3\.fr-par\.scw\.cloud", u.netloc)
        or u.path != f"/gkeyll_tcv_miller_scan_{sid}.tar"
        or not re.fullmatch(r'"[0-9a-f]{32}(-[0-9]+)?"', etag)
        or not re.fullmatch(r"[0-9a-f]{64}", sha256)
    ):
        raise ValueError("Unexpected source or scope")
    if not (0 <= saved <= size - 512) or bool(prefix) != bool(saved):
        raise ValueError("Bad prefix extent")
    if saved and (
        prefix.name != sid + ".part"
        or prefix.is_symlink()
        or not prefix.is_file()
        or prefix.stat().st_size != saved
        or not re.fullmatch(r"[0-9a-f]{64}", prefix_sha256)
    ):
        raise ValueError("Wrong prefix")
    if shutil.disk_usage(root).free < size - saved + 10_000_000_000:
        raise OSError("Insufficient space for verified cache and export")
    out = root / (sid + (".suffix" if saved else ".tar"))
    marker = out.with_suffix(".json")
    if any(p.exists() or p.is_symlink() for p in (out, marker)):
        raise FileExistsError("Existing capture")
    first = time.time()
    last = -1
    h = hashlib.sha256()
    count = 0
    print(sid, "stage", size, "retained prefix", saved, flush=True)
    with out.open("xb") as f:
        for buf in ranges(url, etag, size):
            n = min(len(buf), max(0, saved - count))
            data = memoryview(buf)
            if n:
                h.update(data[:n])
                if count + n == saved and h.hexdigest() != prefix_sha256:
                    raise ValueError("Stored prefix and source differ")
            h.update(data[n:])
            f.write(data[n:])
            count += len(data)
            now = time.time()
            if now - last >= 20 or count == size:
                print(sid, count, "/", size, round(count / 1e6 / (now - first), 1), "MB/s", flush=True)
                last = now
        f.flush()
        os.fsync(f.fileno())
    if count != size or h.hexdigest() != sha256:
        raise ValueError("Sender digest or source length mismatch")
    with out.open("rb") as f:
        if f.seek(-512, os.SEEK_END) != size - saved - 512 or f.read(512) != bytes(512):
            raise ValueError("Invalid object ending")
    print(sid, "source verified; disk readback", flush=True)
    if readback(([prefix] if saved else []) + [out]) != sha256:
        raise OSError("Staged bytes differ from sender digest")
    receipt = {
        "id": sid,
        "bytes": size,
        "sha256": sha256,
        "manifest_sha256": PIN,
        "start": first,
        "elapsed": time.time() - first,
        "prefix_bytes": saved,
    }
    atomic(marker, receipt)
    print(sid, "verified on disk", count, flush=True)
    return receipt
