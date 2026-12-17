#!/usr/bin/env python3
"""Upload the 32 original Gkeyll TCV tar files to a private, pre-authorized Scaleway bucket.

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
import time
import urllib.parse
import xml.etree.ElementTree as ET
from concurrent import futures
from pathlib import Path

# Frozen geometry training ladder. Checked against e0.manifest in the repository tests.
PIN = "b4143ea96c5e437f22a1174d61c610075f89c7414fd0f8efe621e3e1bbdcae2f"
PART = 512 << 20
RUNS = {
    "00192": 234_576_595_456,
    "00193": 242_362_428_928,
    "00194": 246_904_524_288,
    "00195": 256_759_888_384,
    "00220": 197_744_800_256,
    "00221": 196_849_850_880,
    "00222": 202_255_911_424,
    "00223": 205_530_690_048,
    "00036": 355_608_119_808,
    "00037": 344_702_645_248,
    "00038": 351_283_813_376,
    "00039": 348_504_999_424,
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
}
PILOT = tuple(RUNS)[:8]
REMAINING = tuple(RUNS)[8:]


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
    stream.seek(-1024, os.SEEK_END)
    check(stream.read(1024) == bytes(1024), f"{key}: missing tar terminator")
    stream.seek(0)
    return identity(s)


def upload(stream, key, size, item, jobs, part_size=PART):
    sig = inspect_file(stream, key, size)
    check(len(item["parts"]) == math.ceil(size / part_size), "Wrong upload size")
    if present(item, key, size):
        print(f"{key}: already present at expected length, skipping", flush=True)
        return
    existing = parts(item)
    print(f"{key}: {len(existing)}/{len(item['parts'])} parts stored; checking source", flush=True)
    full = hashlib.sha256()
    expected = {}
    pending = set()
    with futures.ThreadPoolExecutor(max_workers=jobs) as pool:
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
                pending.add(pool.submit(send_part, link, payload, digest))
            del payload
            if i % 10 == 0:
                print(f"{key}: read {i}/{len(item['parts'])} parts", flush=True)
        for task in pending:
            task.result()
    check(stream.tell() == size and identity(os.fstat(stream.fileno())) == sig, "Source changed")
    finish(item, key, full.hexdigest(), expected)
    print(f"{key}: complete · SHA256 {full.hexdigest()}", flush=True)


def select(args):
    chosen = PILOT if args.train8 else REMAINING if args.remaining else args.only or RUNS
    check(len(chosen) == len(set(chosen)) and set(chosen) <= set(RUNS), "Duplicate or unknown ID")
    return [s for s in RUNS if s in chosen]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, help="directory containing the original .tar files")
    parser.add_argument("--ticket", type=Path, help="private .ticket.gz file, used only for uploads")
    parser.add_argument(
        "--jobs",
        type=int,
        choices=range(1, 5),
        default=2,
        help="parallel parts of one file (default 2)",
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--train8", action="store_true", help="eight pilots only")
    group.add_argument("--remaining", action="store_true", help="24 non-pilots only")
    group.add_argument("--only", nargs="+", metavar="ID", help="specific five-digit IDs")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--list", action="store_true", help="print exact filenames and sizes; no network")
    mode.add_argument("--check", action="store_true", help="check selected files; no network")
    mode.add_argument("--probe", action="store_true", help="check remote status without uploading")
    mode.add_argument("--upload", action="store_true", help="upload selected files, pilots first")
    args = parser.parse_args()
    ids = select(args)
    if args.list:
        for sid in ids:
            print(name(sid), RUNS[sid])
        print(len(ids), "archives;", sum(RUNS[s] for s in ids), "bytes")
        return
    if args.upload or args.probe:
        check(args.ticket, "Specify --ticket PATH")
        doc = ticket(args.ticket)
        ids = [sid for sid in ids if sid in doc["items"]]
        check(ids, "No selected runs in this ticket")
        expiry = time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime(doc["expires"]))
        print(f"Paris: {doc['bucket']} · {len(ids)} archives · expires {expiry}", flush=True)
        if args.probe:
            for sid in ids:
                item = doc["items"][sid]
                if present(item, name(sid), RUNS[sid]):
                    print(sid, "present at expected size", flush=True)
                else:
                    print(sid, f"{len(parts(item))}/{len(item['parts'])} parts stored", flush=True)
            return
    check(args.source and args.source.is_dir(), "Specify --source DIR")
    for sid in ids:
        path = args.source / name(sid)
        check(not path.is_symlink() and path.is_file(), f"Expected a regular file: {path.name}")
        with path.open("rb") as src:
            if args.check:
                inspect_file(src, path.name, RUNS[sid])
                print(path.name, "size, root and terminator OK")
            else:
                upload(src, path.name, RUNS[sid], doc["items"][sid], args.jobs)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit("Interrupted. Rerun the same command to resume.")
    except UploadError as err:
        sys.exit(str(err))
    except Exception as err:  # noqa: BLE001 — signed URLs must never reach stderr.
        # Report only the error class; HTTP exceptions can include a bearer URL.
        sys.exit(
            f"Stopped: {type(err).__name__}. Check files, ticket and connectivity; contact recipient."
        )
