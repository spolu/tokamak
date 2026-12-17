#!/usr/bin/env python3
"""Upload one original Gkeyll TCV archive. Rerun the same command to resume.

Python 3.9+, standard library only. Never print or forward a ticket or signed URL.
"""

import argparse
import base64
import gzip
import hashlib
import http.client
import json
import math
import os
import random
import re
import ssl
import stat
import sys
import tarfile
import threading
import time
import urllib.parse
import xml.etree.ElementTree as ET
from concurrent import futures
from pathlib import Path

# Requested archive IDs and byte counts, checked against the source manifest.
PIN = "b4143ea96c5e437f22a1174d61c610075f89c7414fd0f8efe621e3e1bbdcae2f"
PART = 512 << 20
RUNS = {
    "00036": 355_608_119_808,
    "00037": 344_702_645_248,
    "00038": 351_283_813_376,
    "00039": 348_504_999_424,
    "00044": 378_506_714_624,
    "00045": 354_314_908_672,
    "00046": 354_284_077_056,
    "00047": 350_579_057_152,
    "00048": 351_563_391_488,
    "00049": 351_408_085_504,
    "00050": 349_368_805_888,
    "00051": 348_474_012_160,
    "00056": 328_261_899_776,
    "00057": 317_075_863_040,
    "00058": 320_474_794_496,
    "00059": 323_935_339_008,
    "00072": 361_537_068_544,
    "00073": 357_274_485_248,
    "00074": 355_049_862_656,
    "00075": 354_279_648_256,
    "00084": 368_522_293_760,
    "00085": 370_622_021_120,
    "00086": 368_552_906_752,
    "00087": 370_498_535_424,
    "00140": 347_754_556_928,
    "00141": 346_735_607_296,
    "00142": 350_103_709_184,
    "00143": 353_502_647_808,
    "00144": 323_594_479_104,
    "00145": 323_408_079_360,
    "00146": 324_489_641_472,
    "00147": 329_155_846_656,
    "00192": 234_576_595_456,
    "00193": 242_362_428_928,
    "00194": 246_904_524_288,
    "00195": 256_759_888_384,
    "00220": 197_744_800_256,
    "00221": 196_849_850_880,
    "00222": 202_255_911_424,
    "00223": 205_530_690_048,
    "00224": 222_247_375_360,
    "00225": 229_971_292_672,
    "00226": 231_021_811_200,
    "00227": 232_227_534_336,
    "00252": 216_406_863_360,
    "00253": 220_793_813_504,
    "00254": 216_251_870_720,
    "00255": 219_801_102_336,
}


class UploadError(Exception):
    pass


def check(ok, why):
    if not ok:
        raise UploadError(why)


def name(sid):
    return f"gkeyll_tcv_miller_scan_{sid}.tar"


def digest_size(key):
    return len(key) + 67  # 64 hex digits, two spaces, basename, newline


def ticket(path):
    check(not path.is_symlink() and path.is_file(), "Expected a private ticket file")
    check(not (path.stat().st_mode & 0o077), "Restrict the ticket first: chmod 600 TICKET")
    with gzip.open(path, "rb") as f:
        doc = json.loads(f.read(32 << 20))
    check(doc["version"] == 1 and doc["manifest"] == PIN and doc["part"] == PART, "Wrong ticket")
    check(doc["expires"] > time.time(), "Ticket expired; ask for a refresh and rerun")
    check(re.fullmatch(r"gkeyll-train32-[a-f0-9]{10}", doc["bucket"]), "Invalid bucket")
    host = doc["bucket"] + ".s3.fr-par.scw.cloud"
    check(doc["items"] and set(doc["items"]) <= set(RUNS), "Unexpected runs")
    for sid, item in doc["items"].items():
        count = math.ceil(RUNS[sid] / PART)
        check(len(item["parts"]) == count <= 1000, "Invalid part count")
        for field in ("head", "check_head", "checksum", "listing", "finish", "parts"):
            key = name(sid) + (".sha256" if field in ("check_head", "checksum") else "")
            links = item[field] if field == "parts" else [item[field]]
            for i, link in enumerate(links, 1):
                u = urllib.parse.urlsplit(link)
                check(
                    (u.scheme, u.netloc, u.path, u.fragment) == ("https", host, "/" + key, ""),
                    "Wrong destination",
                )
                q = urllib.parse.parse_qs(u.query)
                check(
                    q.get("X-Amz-Algorithm") == ["AWS4-HMAC-SHA256"] and "X-Amz-Signature" in q,
                    "Unsigned ticket",
                )
                if field == "parts":
                    check(q.get("partNumber") == [str(i)] and "uploadId" in q, "Wrong part")
    return doc


def request(method, link, data=None, headers=None, allow=()):
    """Bound retries to the same URL. No redirects, ambient credentials or URLs in errors."""
    u = urllib.parse.urlsplit(link)
    context = ssl.create_default_context()
    if sys.platform == "darwin" and not context.get_ca_certs() and Path("/etc/ssl/cert.pem").is_file():
        context.load_verify_locations(cafile="/etc/ssl/cert.pem")
    for attempt in range(5):
        con = http.client.HTTPSConnection(u.netloc, timeout=600, context=context)
        try:
            con.request(method, u.path + "?" + u.query, body=data, headers=headers or {})
            res = con.getresponse()
            body = res.read((2 << 20) + 1)
            check(len(body) <= 2 << 20, "Oversized S3 response")
            if res.status == 200 or res.status in allow:
                return res.status, res.headers, body
            if res.status == 403:
                raise UploadError("Access denied or expired ticket; ask for a refreshed ticket")
            if res.status not in (408, 425, 429, 500, 502, 503, 504):
                raise UploadError(f"S3 returned HTTP {res.status}; stop and contact the recipient")
            reason = f"HTTP {res.status}"
        except ssl.SSLCertVerificationError:
            raise UploadError("TLS verification failed") from None
        except (OSError, http.client.HTTPException) as exc:
            reason = type(exc).__name__
        finally:
            con.close()
        if attempt < 4:
            print(f"Retrying {method}: {reason}", flush=True)
            time.sleep(2**attempt + random.random())
    raise UploadError(f"{method} failed: {reason}. Rerun to resume.")


def md5(data):
    # Transport-integrity check only. SHA-256 covers the entire original.
    return hashlib.md5(data, usedforsecurity=False).digest()


def tag(headers):
    return headers.get("ETag", "").strip('"').lower()


def checksum(data):
    return {"Content-MD5": base64.b64encode(md5(data)).decode("ascii")}


def parts(item):
    _, _, raw = request("GET", item["listing"])
    root = ET.fromstring(raw)
    check(root.tag.split("}")[-1] == "ListPartsResult", "Invalid part listing")
    check(root.findtext("{*}IsTruncated") == "false", "Incomplete part listing")
    found = {}
    for entry in root.findall("{*}Part"):
        i = int(entry.findtext("{*}PartNumber"))
        check(i not in found and 1 <= i <= len(item["parts"]), "Unexpected remote part")
        found[i] = (int(entry.findtext("{*}Size")), entry.findtext("{*}ETag").strip('"').lower())
    return found


def present(item, key, size):
    status, meta, _ = request("HEAD", item["head"], allow=(404,))
    if status == 404:
        return False
    check(int(meta["Content-Length"]) == size, "Remote archive length mismatch")
    _, sidecar, _ = request("HEAD", item["check_head"])
    check(int(sidecar["Content-Length"]) == digest_size(key), "Wrong checksum file length")
    return True


def send_part(link, payload, expected):
    _, meta, _ = request(
        "PUT", link, payload, {"Content-MD5": base64.b64encode(expected).decode("ascii")}
    )
    check(tag(meta) == expected.hex(), "Part checksum mismatch")


def duration(seconds):
    minutes, seconds = divmod(math.ceil(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    return (f"{hours}h{minutes:02d}" if hours else str(minutes)) + f"m{seconds:02d}s"


class Progress:
    """Report server-confirmed parts, including while a PUT is blocked or retrying."""

    def __init__(self, key, size, stored):
        self.label = key.removeprefix("gkeyll_tcv_miller_scan_")
        self.size = size
        self.stored = stored
        self.sent = 0
        self.started = None
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self.report, daemon=True)

    def send(self, link, payload, expected):
        with self.lock:
            if self.started is None:
                self.started = time.monotonic()
        send_part(link, payload, expected)
        with self.lock:
            self.sent += len(payload)

    def line(self, *, complete=False):
        with self.lock:
            sent = self.sent
            elapsed = time.monotonic() - self.started if self.started is not None else 0
        done = self.stored + sent
        remaining = self.size - done
        rate = sent / elapsed if elapsed > 0 else 0
        speed = f"{rate / 1e6:.1f}" if rate else "--"
        eta = duration(remaining / rate) if rate else "--"
        if not remaining:
            eta = "0m00s" if complete else "--  verifying"
        percent = min(99.9, 100 * done / self.size) if remaining else 100
        return (
            f"{self.label}  {percent:.1f}%  {done / 1e9:.1f}/{self.size / 1e9:.1f} GB"
            f"  {speed} MB/s  ETA {eta}"
        )

    def report(self):
        while not self.stop.wait(10):
            print(self.line(), flush=True)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.stop.set()
        self.thread.join()


def finish(item, key, sha, expected):
    check(parts(item) == expected, "Remote part inventory changed; no completion")
    body = f"{sha}  {key}\n".encode("ascii")
    headers = {"If-None-Match": "*", **checksum(body)}
    request("PUT", item["checksum"], body, headers, allow=(412,))
    _, meta, _ = request("HEAD", item["check_head"])
    check(tag(meta) == md5(body).hex(), "Source SHA-256 conflicts with existing checksum")
    root = ET.Element("CompleteMultipartUpload")
    for i, (_, digest) in sorted(expected.items()):
        node = ET.SubElement(root, "Part")
        ET.SubElement(node, "PartNumber").text = str(i)
        ET.SubElement(node, "ETag").text = f'"{digest}"'
    status, _, raw = request(
        "POST", item["finish"], ET.tostring(root), {"Content-Type": "application/xml"}, allow=(404,)
    )
    # A lost completion ACK can lead to NoSuchUpload on a retry. Confirm via HEAD.
    if status == 200:
        check(
            ET.fromstring(raw).tag.split("}")[-1] == "CompleteMultipartUploadResult",
            "Completion failed",
        )
    check(present(item, key, sum(n for n, _ in expected.values())), "Remote archive missing")


def identity(s):
    return (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns)


def inspect_file(stream, key, size):
    s = os.fstat(stream.fileno())
    check(stat.S_ISREG(s.st_mode) and s.st_size == size, f"{key}: expected {size} bytes")
    stream.seek(0)
    head = tarfile.TarInfo.frombuf(stream.read(512), "utf-8", "strict")
    check(head.isdir() and head.name.rstrip("/") == key[:-4], f"{key}: unexpected tar root")
    # The original htar archives can end in just one zero block. Never repad the source.
    block = tarfile.BLOCKSIZE
    stream.seek(-block, os.SEEK_END)
    check(stream.read(block) == bytes(block), f"{key}: missing tar terminator")
    stream.seek(0)
    return identity(s)


def upload(stream, key, size, item, jobs, part_size=PART):
    sig = inspect_file(stream, key, size)
    check(len(item["parts"]) == math.ceil(size / part_size), "Wrong upload size")
    if present(item, key, size):
        print(f"{key}: already present at expected length, skipping", flush=True)
        return
    existing = parts(item)
    for i, (n, _) in existing.items():
        check(n == min(part_size, size - (i - 1) * part_size), f"{key}: wrong stored size for part {i}")
    progress = Progress(key, size, sum(n for n, _ in existing.values()))
    print(f"{progress.line()}  {len(existing)}/{len(item['parts'])} parts stored", flush=True)
    full = hashlib.sha256()
    expected = {}
    pending = set()
    with progress, futures.ThreadPoolExecutor(max_workers=jobs) as pool:
        for i, link in enumerate(item["parts"], 1):
            if len(pending) >= jobs:
                done, pending = futures.wait(pending, return_when=futures.FIRST_COMPLETED)
                for task in done:
                    task.result()
            n = min(part_size, size - (i - 1) * part_size)
            check(n > 0, "Too many parts")
            payload = stream.read(n)
            check(len(payload) == n, "Short read; source changed")
            full.update(payload)
            digest = md5(payload)
            expected[i] = (n, digest.hex())
            if i in existing:
                check(existing[i] == expected[i], f"{key}: remote part {i} differs, stopping")
            else:
                pending.add(pool.submit(progress.send, link, payload, digest))
            del payload
        for task in pending:
            task.result()
        check(stream.tell() == size and identity(os.fstat(stream.fileno())) == sig, "Source changed")
        finish(item, key, full.hexdigest(), expected)
    print(f"{progress.line(complete=True)}  complete  SHA256 {full.hexdigest()}", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument(
        "archive", type=Path, help="path to one original .tar file listed in archives.txt"
    )
    path = parser.parse_args(argv).archive
    sid = next((s for s in RUNS if name(s) == path.name), None)
    check(sid is not None, f"Not a requested archive: {path.name}. See archives.txt")
    check(path.is_file() and not path.is_symlink(), f"Expected a regular file: {path}")

    doc = ticket(Path(__file__).resolve().with_name("upload.ticket.gz"))
    check(sid in doc["items"], f"{path.name}: not covered by this ticket")
    with path.open("rb") as src:
        upload(src, path.name, RUNS[sid], doc["items"][sid], jobs=2)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit("Interrupted. Rerun the same command to resume.")
    except UploadError as err:
        sys.exit(str(err))
    except Exception as err:  # noqa: BLE001 - signed URLs must never reach stderr.
        # Report only the error class; HTTP exceptions can include a bearer URL.
        sys.exit(
            f"Stopped: {type(err).__name__}. Check files, ticket and connectivity; contact recipient."
        )
