"""Read-only E10 replication inputs. Verify entire E0 objects, retain only ni and phi windows."""

import argparse
import fcntl
import hashlib
import io
import json
import os
import re
import shutil
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import requests
from forecast import exports

from e0 import physics
from e9.dataset import ROSTER

from . import channels as prior
from .channel_scan import shared
from .surface_panel import ROOT
from .surface_panel import guard as surface_guard

GEOMETRY = "core/geometry.npz"
FIELDS = "core/fields.npy"
CHUNK = 8 << 20
CAP = 99_000_000_000


def guard(panel, out):
    surface_guard(panel.parent, out)
    for folder in (
        ROOT / "results/E10/replication",
        out / "fields",
        out / "geometry",
        out / "receipts",
    ):
        if os.path.lexists(folder / "HOLD"):
            raise RuntimeError("Hold")


def header(raw, frames):
    f = io.BytesIO(raw[:128])
    if (
        np.lib.format.read_magic(f) != (1, 0)
        or np.lib.format.read_array_header_1_0(f)
        != ((frames, 9, 36, 24, 16), False, np.dtype("<f4"))
        or f.tell() != 128
    ):
        raise ValueError("Core file layout")
    if len(raw) != 128 + frames * 9 * 36 * 24 * 16 * 4:
        raise ValueError("Core byte count")
    return np.frombuffer(raw, offset=128, dtype="<f4").reshape(frames, 9, 36, 24, 16)


def marker(index, c):
    entry = index[c.sid]
    raw = Path(entry["marker"]).read_bytes()
    if hashlib.sha256(raw).hexdigest() != entry["pin"]:
        raise ValueError("Marker changed")
    core = json.loads(Path(entry["core/index.json"]).read_bytes())
    if tuple(core["fields"]) != physics.CORE or tuple(core["units"]) != physics.UNITS:
        raise ValueError("Wrong core fields or units")
    return json.loads(raw)["objects"]


def cohort(panel):
    index, clocks, ends = prior.verify(panel)
    spans = shared(clocks)
    pairs = prior.pairs()
    roster = [c for ab in sorted(pairs, key=lambda ab: ab[0] not in ROSTER) for c in ab]
    starts = {c: min(ends[c.group] - 200, spans[c.kappa].start) for c in roster}
    if len(starts) != 232 or not all(0 <= starts[c] <= len(clocks[c][0]) - 200 for c in roster):
        raise ValueError("Wrong matched panel")
    return index, clocks, ends, spans, starts


def locations(out, c, objects):
    return (
        out / "fields" / (c.sid + ".npy"),
        out / "geometry" / (objects[GEOMETRY]["sha256"] + ".npz"),
        out / "receipts" / (c.sid + ".json"),
    )


def verify_cut(c, item, start, fields):
    if (
        fields.shape != (len(item["ni"]) - start, 2, 36, 24, 16)
        or fields.dtype != np.dtype("<f4")
        or not np.isfinite(fields).all()
    ):
        raise ValueError("Invalid compact state: " + c.sid)
    for i, values in enumerate((item["ni"], item["moment9"][:, 8])):
        np.testing.assert_array_equal(
            np.take(fields[:, i, ..., 8], prior.SITES, axis=1), values[start:]
        )


def restore(out, c, entry, objects, start, frames):
    f, g, p = locations(out, c, objects)
    if any(v.is_symlink() for v in (f, g, p)):
        raise ValueError("Symlink")
    proof = json.loads(p.read_bytes())
    if (proof["id"], proof["pin"], proof["start"], proof["frames"], proof["source"]) != (
        c.sid,
        entry["pin"],
        start,
        frames,
        objects[FIELDS]["sha256"],
    ):
        raise ValueError("Invalid cut evidence")
    exports.verify_file(g, objects[GEOMETRY])
    exports.verify_file(f, proof["derived"])
    return f, g


class Reader:
    """Pinned anonymous GETs only, no ambient credentials, redirects or unbounded retries."""

    def __init__(self, panel, out):
        self.panel, self.out = panel, out
        self.host = re.search(
            r"https://gkeyll-e0-exports-[a-f0-9]{12}\.s3\.fr-par\.scw\.cloud/",
            (ROOT / "results/E0/exports.md").read_text(),
        )[0]
        self.local = threading.local()
        self.mutex = threading.Lock()
        self.journal = out / "requests.log"
        self.charged = (
            sum(int(row.split()[0]) for row in self.journal.read_text().splitlines())
            if self.journal.exists()
            else 0
        )
        self.start = time.monotonic()

    def reserve(self, length):
        with self.mutex:
            guard(self.panel, self.out)
            if (
                self.charged + length > CAP
                or time.monotonic() - self.start > 14400
                or shutil.disk_usage(self.out).free < 15_000_000_000
            ):
                raise RuntimeError("Transfer, time or disk limit")
            with self.journal.open("a") as f:
                print(length, time.time_ns(), file=f, flush=True)
            self.charged += length

    def get(self, c, key, meta, begin=0, end=None):
        if key not in (FIELDS, GEOMETRY, "_verified.json"):
            raise ValueError("Unexpected object")
        if not hasattr(self.local, "session"):
            self.local.session = requests.Session()
            self.local.session.trust_env = False
        ranged = end is not None
        stop = end if ranged else meta["bytes"]
        n = stop - begin
        headers = {"Accept-Encoding": "identity"}
        if "etag" in meta:
            headers["If-Match"] = meta["etag"]
        if ranged:
            headers["Range"] = f"bytes={begin}-{stop - 1}"
        for attempt in range(4):
            self.reserve(n)
            try:
                with self.local.session.get(
                    self.host + c.prefix + key,
                    headers=headers,
                    stream=True,
                    allow_redirects=False,
                    timeout=(8, 45),
                ) as response:
                    h = response.headers
                    if response.status_code in (408, 429, 500, 502, 503, 504):
                        raise requests.ConnectionError("Retryable status")
                    if (
                        response.status_code != (206 if ranged else 200)
                        or int(h["Content-Length"]) != n
                        or h.get("Content-Encoding", "identity") != "identity"
                    ):
                        raise ValueError("Unexpected HTTP response " + str(response.status_code))
                    if "etag" in meta and (
                        h["ETag"] != meta["etag"] or h["x-amz-meta-sha256"] != meta["sha256"]
                    ):
                        raise ValueError("Changed object version")
                    if ranged and h["Content-Range"] != f"bytes {begin}-{stop - 1}/{meta['bytes']}":
                        raise ValueError("Range mismatch")
                    data = b"".join(response.iter_content(1 << 20))
                    if len(data) != n:
                        raise requests.ConnectionError("Short response")
                    return data
            except requests.exceptions.SSLError:
                raise
            except requests.RequestException:
                if attempt == 3:
                    raise RuntimeError("GET attempts exhausted") from None
                time.sleep(2**attempt)
        raise AssertionError("No GET")

    def receive(self, c, key, meta, pool):
        n = meta["bytes"]
        if key == FIELDS:

            def piece(start):
                return self.get(c, key, meta, start, min(n, start + CHUNK))

            raw = b"".join(pool.map(piece, range(0, n, CHUNK)))
        else:
            raw = self.get(c, key, meta)
        if len(raw) != n or hashlib.sha256(raw).hexdigest() != meta["sha256"]:
            raise ValueError("Full object SHA-256 mismatch")
        return raw


def local_file(root, c, key):
    for name in ("h1/receipts", "inputs", "eddies/inputs"):
        p = root / name / c.prefix / key
        if p.is_file():
            if p.is_symlink() or any(
                os.path.lexists(parent / "HOLD") for parent in p.resolve().parents
            ):
                raise RuntimeError("Held or linked cache")
            return p
    return None


def acquire(reader, pool, root, c, entry, objects, start, clock):
    out = reader.out
    fields, geometry, receipt = locations(out, c, objects)
    frames = len(clock[0])
    if receipt.exists():
        restore(out, c, entry, objects, start, frames)
        return "existing"
    if fields.exists():
        raise RuntimeError("Uncommitted cut; inspect")
    paths = {k: local_file(root, c, k) for k in (FIELDS, GEOMETRY)}
    if not paths[FIELDS] or (not geometry.exists() and not paths[GEOMETRY]):
        reader.receive(
            c,
            "_verified.json",
            {"bytes": Path(entry["marker"]).stat().st_size, "sha256": entry["pin"]},
            pool,
        )
    if not geometry.exists():
        raw = (
            paths[GEOMETRY].read_bytes()
            if paths[GEOMETRY]
            else reader.receive(c, GEOMETRY, objects[GEOMETRY], pool)
        )
        exports.install(geometry, [raw], objects[GEOMETRY])
    exports.verify_file(geometry, objects[GEOMETRY])
    if paths[FIELDS]:
        exports.verify_file(paths[FIELDS], objects[FIELDS])
        data = np.load(paths[FIELDS], allow_pickle=False, mmap_mode="r")
    else:
        raw = reader.receive(c, FIELDS, objects[FIELDS], pool)
        data = header(raw, frames)
    if data.shape != (frames, 9, 36, 24, 16) or data.dtype != np.dtype("<f4"):
        raise ValueError("Core shape")
    cut = np.take(data[start:], [1, 8], axis=1)
    verify_cut(c, prior.read_case(c, entry, clock), start, cut)
    guard(reader.panel, out)
    with NamedTemporaryFile(dir=fields.parent) as tmp:
        np.save(tmp, cut, allow_pickle=False)
        tmp.flush()
        os.fsync(tmp.fileno())
        os.link(tmp.name, fields)
    proof = {
        "id": c.sid,
        "pin": entry["pin"],
        "start": start,
        "frames": frames,
        "source": objects[FIELDS]["sha256"],
        "derived": {"bytes": fields.stat().st_size, "sha256": exports.digest(fields)},
    }
    with receipt.open("x") as f:
        json.dump(proof, f, sort_keys=True)
    return "local" if paths[FIELDS] else "verified"


def main(root, panel, out, workers):
    os.umask(0o077)
    if not 1 <= workers <= 12:
        raise ValueError("Invalid concurrency")
    guard(panel, out)
    out.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (out / "lock").open("a") as lock, ThreadPoolExecutor(workers) as pool:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (out / "complete.json").exists():
            raise FileExistsError("Acquisition closed")
        for k in ("fields", "geometry", "receipts"):
            (out / k).mkdir(exist_ok=True, mode=0o700)
        reader = Reader(panel, out)
        index, clocks, _, _, starts = cohort(panel)
        initial = reader.charged
        for i, (c, start) in enumerate(starts.items(), 1):
            guard(panel, out)
            how = acquire(reader, pool, root, c, index[c.sid], marker(index, c), start, clocks[c])
            elapsed = time.monotonic() - reader.start
            print(
                time.strftime("%F %T %Z"),
                f"{i}/{len(starts)}",
                c.sid,
                how,
                f"{reader.charged / 1e9:.3f} GB reserved",
                f"{(reader.charged - initial) / 1e6 / elapsed:.2f} MB/s",
                flush=True,
            )
        with (out / "complete.json").open("x") as f:
            json.dump(
                {
                    "cases": len(starts),
                    "reserved": reader.charged,
                    "receipts": {
                        c.sid: exports.digest(out / "receipts" / (c.sid + ".json")) for c in starts
                    },
                },
                f,
                sort_keys=True,
            )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "panel", "out"):
        cli.add_argument(k, type=Path)
    cli.add_argument("--workers", type=int, default=8)
    main(**vars(cli.parse_args()))
