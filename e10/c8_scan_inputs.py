"""E10-C8-R: one read-only pass over pinned E0 reduced exports. No solver or credentials."""

import argparse
import fcntl
import hashlib
import io
import json
import os
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import requests
from forecast import e5_panel, exports

from e0 import moment9

from . import c8_drift as d
from . import c8_phase as ph
from . import channels
from . import replica_inputs as prior
from .c8 import require

EXTRA = "extended/fields.npy"
MARKERS = "f03ff758063fde2fc5bef43ff75e6b7bb0385df4a68a3543c7363e0defae2747"
COMPACT = "f90ce61125142cd5dc716d7051f1325f10acbbf4f4498588e573f194223f4f30"
CAP = 330_000_000_000
COLS = (0, 1, 6, 7, 8)


def guard(root, out, *other):
    d.guard(root, out)
    repo = exports.SPLIT.parent
    for folder in (
        repo / ".e0",
        repo / ".cache",
        root / "zero4",
        root / "zero4/rtx1",
        root / "inspect-c8",
        root / "inspect-c8/tir",
        *(repo / "results/E10/c8" / k for k in ("theory", "identification", "replication")),
        *other,
    ):
        require(not any(os.path.lexists(folder / n) for n in ("STOP", "HOLD")), "Stopped")


def panel_index(panel, cache):
    index, clocks, ends = channels.verify(panel)
    roster = e5_panel.training()
    pins = "".join(f"{c.sid}:{index[c.sid]['pin']}\n" for c in roster)
    require(hashlib.sha256(pins.encode()).hexdigest() == MARKERS, "Different training panel")
    done = cache / "complete.json"
    require(exports.digest(done) == COMPACT, "Not the verified compact potential cache")
    receipts = json.loads(done.read_bytes())["receipts"]
    require(sum(c.sid in receipts for c in roster) == 216, "Wrong potential coverage")
    return index, clocks, ends, receipts


def times(frames, end):
    require(200 <= end <= frames, "Incomplete clock")
    origins = np.array(ph.POSITIONS) + np.array([frames, end])[:, None] - 200
    return np.unique(origins[..., None] + np.arange(3)), origins


def decode(raw, shape):
    f = io.BytesIO(raw[:128])
    require(np.lib.format.read_magic(f) == (1, 0), "Wrong array version")
    require(
        np.lib.format.read_array_header_1_0(f) == (shape, False, np.dtype("<f4"))
        and f.tell() == 128
        and len(raw) == 128 + int(np.prod(shape)) * 4,
        "Wrong array layout",
    )
    return np.frombuffer(raw, offset=128, dtype="<f4").reshape(shape)


class ScanReader(prior.Reader):
    """Use the previous anonymous endpoint and a separate, durable byte budget."""

    def __init__(self, root, panel, cache, out):
        super().__init__(panel, out)
        self.root, self.cache = root, cache

    def check(self):
        guard(
            self.root,
            self.out,
            self.panel.parent,
            self.cache,
            self.cache.parent,
            *(self.cache / p for p in ("fields", "receipts", "geometry")),
        )

    def reserve(self, length):
        with self.mutex:
            self.check()
            require(
                self.charged + length <= CAP
                and time.monotonic() - self.start < 6 * 3600
                and shutil.disk_usage(self.out).free > 15_000_000_000,
                "Transfer, disk or time limit",
            )
            with self.journal.open("a") as f:
                print(length, time.time_ns(), file=f, flush=True)
                os.fsync(f.fileno())
            self.charged += length

    def extra(self, case, meta, pool):
        require(case in e5_panel.training() and case.role == "fit", "Not train220")
        size = meta["bytes"]
        require(0 < size < 2_000_000_000, "Unexpected size")
        raw = bytearray(size)

        def chunk(lo):
            hi = min(size, lo + prior.CHUNK)
            if not hasattr(self.local, "session"):
                self.local.session = requests.Session()
                self.local.session.trust_env = False
            headers = {
                "If-Match": meta["etag"],
                "Range": f"bytes={lo}-{hi - 1}",
                "Accept-Encoding": "identity",
            }
            for i in range(4):
                self.reserve(hi - lo)
                try:
                    with self.local.session.get(
                        self.host + case.prefix + EXTRA,
                        headers=headers,
                        stream=True,
                        allow_redirects=False,
                        timeout=(8, 45),
                    ) as r:
                        if r.status_code in (408, 429, 500, 502, 503, 504):
                            raise requests.ConnectionError("Transient status")
                        h = r.headers
                        require(
                            r.status_code == 206
                            and int(h["Content-Length"]) == hi - lo
                            and h["Content-Range"] == f"bytes {lo}-{hi - 1}/{size}"
                            and h.get("Content-Encoding", "identity") == "identity"
                            and h["ETag"] == meta["etag"]
                            and h["x-amz-meta-sha256"] == meta["sha256"],
                            "Changed object or range",
                        )
                        pos = lo
                        for block in r.iter_content(1 << 20):
                            require(pos + len(block) <= hi, "Oversize chunk")
                            raw[pos : pos + len(block)] = block
                            pos += len(block)
                        if pos != hi:
                            raise requests.ConnectionError("Short range")
                        return
                except requests.exceptions.SSLError:
                    raise
                except requests.RequestException:
                    if i == 3:
                        raise RuntimeError("Read attempts exhausted") from None
                    time.sleep(2**i)

        tuple(pool.map(chunk, range(0, size, prior.CHUNK)))
        require(hashlib.sha256(raw).hexdigest() == meta["sha256"], "Full object digest mismatch")
        return raw


def compare_density(native, diagnostic):
    """Separate M0 and BiMaxwellian channels may round to adjacent float32 values."""
    require(
        native.shape == diagnostic.shape
        and native.dtype == diagnostic.dtype == np.dtype("<f4")
        and np.isfinite(native).all()
        and np.isfinite(diagnostic).all(),
        "Density identity support",
    )
    different = native != diagnostic
    a, b = native[different], diagnostic[different]
    require(np.array_equal(np.nextafter(a, b), b), "Ion density differs by more than one ULP")
    return int(different.sum())


def check_rows(x, slots, cut):
    require(
        x.shape == (len(slots), len(COLS), 36, 24, 16)
        and x.dtype == np.dtype("<f4")
        and np.isfinite(x).all(),
        "Invalid reduced data",
    )
    np.testing.assert_array_equal(
        x[..., 8].take(channels.SITES, axis=2), cut["moment9"][slots][:, COLS]
    )


def atomic(out, name, writer):
    with NamedTemporaryFile(dir=out) as f:
        writer(f)
        f.flush()
        os.fsync(f.fileno())
        os.link(f.name, out / name)


def write_json(out, name, row):
    atomic(out, name, lambda f: f.write(json.dumps(row, sort_keys=True, allow_nan=False).encode()))


def load(out, c, entry, slots):
    path = out / (c.sid + ".npz")
    proof = json.loads((out / (c.sid + ".json")).read_bytes())
    require(
        not path.is_symlink()
        and proof["pin"] == entry["pin"]
        and proof["case"] == c.sid
        and proof["sha256"] == exports.digest(path),
        "Invalid derived receipt",
    )
    with np.load(path, allow_pickle=False) as rec:
        np.testing.assert_array_equal(slots, rec["slots"])
        return rec["fields"]


def acquire(reader, pool, c, index, clocks, ends, receipts):
    reader.check()
    require(c in e5_panel.training(), "Unexpected run")
    root, out = reader.root, reader.out
    entry = index[c.sid]
    meta = prior.marker(index, c)
    frames = len(clocks[c][0])
    slots, _ = times(frames, ends[c.group])
    cut = channels.read_case(c, entry, clocks[c])
    receipt, payload = c.sid + ".json", c.sid + ".npz"
    if (out / receipt).exists():
        check_rows(load(out, c, entry, slots), slots, cut)
        return "retained"
    require(not (out / payload).exists(), "Uncommitted payload; inspect")
    ext = prior.local_file(root, c, EXTRA)
    if not ext or c.sid not in receipts:
        reader.receive(
            c,
            "_verified.json",
            {"bytes": Path(entry["marker"]).stat().st_size, "sha256": entry["pin"]},
            pool,
        )
    if c.sid in receipts:
        path = reader.cache / "receipts" / receipt
        require(exports.digest(path) == receipts[c.sid], "Changed compact receipt")
        start = json.loads(path.read_bytes())["start"]
        f, _ = prior.restore(reader.cache, c, entry, meta, start, frames)
        require(slots.min() >= start, "Missing compact frame")
        data = np.load(f, mmap_mode="r", allow_pickle=False)[slots - start]
    else:
        raw = reader.receive(c, prior.FIELDS, meta[prior.FIELDS], pool)
        data = decode(raw, (frames, 9, 36, 24, 16))[slots[:, None], [1, 8]]
        del raw
    extra = json.loads(Path(entry["extended/index.json"]).read_bytes())
    labels = [tuple(x) for x in extra["fields_component_units"]]
    ix = []
    for i in COLS[:-1]:
        tag = moment9.FIELDS[i]
        label = (tag, 0, moment9.MOMENTS[tag.split("_")[1]])
        require(labels.count(label) == 1, "Missing native moment")
        ix.append(labels.index(label))
    shape = (frames, len(labels), 36, 24, 16)
    if ext:
        exports.verify_file(ext, meta[EXTRA])
        buf = np.load(ext, allow_pickle=False, mmap_mode="r")
        require(buf.shape == shape and buf.dtype == np.dtype("<f4"), "Invalid local array")
    else:
        buf = decode(reader.extra(c, meta[EXTRA], pool), shape)
    fields = np.empty((len(slots), len(COLS), 36, 24, 16), dtype="<f4")
    fields[:, :4] = buf[slots[:, None], ix]
    del buf
    adjacent = compare_density(fields[:, 1], data[:, 0])
    fields[:, 4] = data[:, 1]
    check_rows(fields, slots, cut)
    reader.check()
    atomic(out, payload, lambda f: np.savez(f, fields=fields, slots=slots))
    write_json(
        out,
        receipt,
        {
            "case": c.sid,
            "pin": entry["pin"],
            "sha256": exports.digest(out / payload),
            "adjacent": adjacent,
        },
    )
    return "local" if ext else "read"


def run(root, panel, cache, out, workers, local_only):
    os.umask(0o077)
    guard(root, out, panel.parent, cache)
    require(1 <= workers <= 12, "Concurrency outside budget")
    out.mkdir(mode=0o700, exist_ok=True)
    with (out / "lock").open("a") as lock, ThreadPoolExecutor(workers) as pool:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        require(not (out / "complete.json").exists(), "Already complete")
        reader = ScanReader(root, panel, cache, out)
        reader.check()
        panel_data = panel_index(panel, cache)
        initial = reader.charged
        roster = sorted(e5_panel.training(), key=lambda c: c not in exports.cohort("pilot"))
        for i, c in enumerate(roster, 1):
            if local_only:
                require(initial == 0, "Not a local preflight")
                if c not in exports.cohort("pilot"):
                    return
                require(prior.local_file(root, c, EXTRA) and c.sid in panel_data[3], "Not local")
            how = acquire(reader, pool, c, *panel_data)
            elapsed = time.monotonic() - reader.start
            print(
                time.strftime("%F %T %Z"),
                i,
                c.sid,
                how,
                reader.charged,
                f"{(reader.charged - initial) / 1e6 / elapsed:.2f} MB/s",
                flush=True,
            )
        reader.check()
        write_json(
            out,
            "complete.json",
            {
                "receipts": {c.sid: exports.digest(out / (c.sid + ".json")) for c in roster},
                "reserved": reader.charged,
            },
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "panel", "cache", "out"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--local-only", action="store_true")
    run(**vars(parser.parse_args()))
