"""Index a completed capture from one explicit cohort. Preserve clocks, gaps and provenance."""

import argparse
import json
import math
import os
import re
import struct
import tarfile
from collections import Counter, defaultdict
from enum import Enum
from pathlib import Path, PurePosixPath

import numpy as np

from e0.fetch import atomic
from e0.joined import Joined
from e0.manifest import PIN, admission, digest
from e0.native import decode, header, htar_footer, validate
from e0.stage import readback

STEP = 2e-6
SPECIES = ("elc", "ion")
# Recorded solver hashes, not inferred from the static geometry (written separately).
REVISIONS = ("75c25360e3de", "6362e2a19fa5")
BM = "BiMaxwellianMoments"
REQUIRED = ("field", *(s + "_" + BM for s in SPECIES))


class TrainingIncrement(Enum):
    """Later disjoint increments; a plain True still admits only the original train32 increment."""

    TRAIN64 = 64
    TRAIN160 = 160
    TRAIN224 = 224


def capture_row(sid, *, extension=False, validation=False):
    """Require one disjoint cohort. Default to the eight reviewed pilots."""
    if isinstance(extension, TrainingIncrement):
        row = admission(sid, pilot=False)
        if (
            validation
            or row["geometry_role"] != "fit"
            or row["geometry_first_train_size"] != extension.value
        ):
            raise ValueError("Not in the requested training increment")
        return row
    if type(extension) is not bool:
        raise ValueError("Use a named training increment")
    if validation:
        row = admission(sid, pilot=False)
        if extension or row["geometry_role"] != "select" or row["geometry_first_train_size"] != 0:
            raise ValueError("Not in the admitted validation cohort")
        return row
    row = admission(sid, pilot=not extension)
    if row["geometry_role"] != "fit" or row["geometry_first_train_size"] != (32 if extension else 8):
        raise ValueError("Not in the admitted training increment")
    return row


def verify(path, *, extension=False, validation=False, prefix=None):
    row = capture_row(path.stem, extension=extension, validation=validation)
    marker = json.loads(path.with_suffix(".json").read_text())
    cut = marker.get("prefix_bytes", 0)
    if prefix is not None and (
        prefix.name != row["id"] + ".part"
        or prefix.is_symlink()
        or not prefix.is_file()
        or prefix.stat().st_size != cut
        or not 0 < cut <= row["listed_bytes"] - 512
    ):
        raise ValueError("Wrong retained prefix")
    if (
        path.suffix != (".tar" if prefix is None else ".suffix")
        or (prefix is None and cut != 0)
        or path.is_symlink()
        or not path.is_file()
        or marker["manifest_sha256"] != PIN
        or marker["id"] != row["id"]
        or marker["bytes"] != row["listed_bytes"]
        or path.stat().st_size + cut != row["listed_bytes"]
        or (digest(path) if prefix is None else readback([prefix, path])) != marker["sha256"]
    ):
        raise ValueError("Need a complete, verified capture")
    return row, marker


def timing(points, step):
    """No interpolation. Use nominal frame IDs only to identify missing outputs."""
    frames = np.array(sorted(points), dtype=np.int64)
    times = np.array([points[i] for i in frames], dtype=np.float64)
    if (
        len(frames) < 2
        or frames[0] < 0
        or frames[-1] > 10000
        or not np.isfinite(times).all()
        or np.any(np.diff(times) <= 0)
    ):
        raise ValueError("Non-monotone, invalid or insufficient timestamps")
    spans = np.diff(frames)
    dt = np.diff(times)
    if step is None:
        step = math.gcd(*spans)
    if step not in (1, 5, 10) or not np.any(spans == step):
        raise ValueError("Cannot identify native cadence")
    if np.any(frames % step) or np.any(abs(times - frames * STEP) > 100e-9):
        raise ValueError("Frame IDs inconsistent with clock")
    return {
        "step": step,
        "count": len(frames),
        "first_s": float(times[0]),
        "last_s": float(times[-1]),
        "dt_min_med_max_s": np.quantile(dt[spans == step], [0, 0.5, 1]).tolist(),
        "missing": sorted(set(range(0, int(frames[-1]) + 1, step)) - points.keys()),
    }


def common(points, keys):
    shared = sorted(set.intersection(*(set(points[k]) for k in keys)))
    result = {}
    for i in shared:
        ts = [points[k][i] for k in keys]
        if not all(math.isfinite(t) for t in ts) or max(ts) - min(ts) > 1e-12:
            raise ValueError(f"Native clocks disagree at frame {i}")
        result[i] = ts[0]
    return result


def describe(h):
    return {
        "dtype": h.dtype,
        "cells": list(h.cells),
        "lower": list(h.lower),
        "upper": list(h.upper),
        "components": h.components,
        "type": h.kind,
        "basis": h.meta.get("basisType"),
        "order": h.meta.get("polyOrder"),
    }


def two_rank_extent(raw, four_rank, *, static):
    """00255 only: prove two complete MPI boxes; never infer or replace an array value."""
    h, other = header(raw), header(four_rank)
    dim = len(h.cells)
    excess = 2 * (2 * dim + 1) * 8  # two obsolete (lower, upper, count) records
    if (
        dim not in (3, 5)
        or h.kind != 3
        or h.dtype != "<f8"
        or not (
            h.meta.get("Git_commit_hash") == REVISIONS[-1]
            or (static and dim == 5 and not h.meta)  # velocity Jacobians carry no metadata
        )
        or describe(h) != describe(other)
        or len(raw) != len(four_rank)
        or struct.unpack_from("<Q", raw, h.offset) != (2,)
        or struct.unpack_from("<Q", four_rank, other.offset) != (4,)
        or not np.isfinite(np.frombuffer(raw[-excess:], dtype="<f8")).all()
        or (static and (h != other or raw[-excess:] != four_rank[-excess:]))
    ):
        raise ValueError("Unexplained MPI overhang")
    validate(four_rank, other)
    validate(memoryview(raw)[:-excess], h)
    return len(raw) - excess


class Archive:
    def __init__(self, path, *, temp=None, extension=False, validation=False, prefix=None):
        self.validation = validation
        self.prefix = prefix
        self.extension = extension
        self.path = path
        self.temp = temp
        self.fd = None

    def __enter__(self):
        self.row, self.marker = verify(
            self.path, extension=self.extension, validation=self.validation, prefix=self.prefix
        )
        self.fd = self.path.open("rb") if self.prefix is None else Joined(self.prefix, self.path)
        try:
            self.index()
        except BaseException:
            self.fd.close()
            raise
        return self

    def __exit__(self, *args):
        self.fd.close()

    def read_at(self, offset, size):
        if isinstance(self.fd, Joined):
            return self.fd.read_at(offset, size)
        return os.pread(self.fd.fileno(), size, offset)

    def index(self):
        root = "gkeyll_tcv_miller_scan_" + self.row["id"]
        self.entries = {}
        self.layouts = {}
        self.revisions = {}
        self.unframed_revisions = {}
        self.clocks = defaultdict(dict)
        skipped = []
        alternates = {}
        restart = self.validation and self.row["id"] == "00255"
        with tarfile.open(fileobj=self.fd, mode="r:") as tar:
            for f in tar:
                if htar_footer(f, self.fd, self.marker["bytes"]):
                    skipped.append(["htar consistency record", f.size])
                    continue
                name = PurePosixPath(f.name)
                if (
                    name.is_absolute()
                    or ".." in name.parts
                    or not name.parts
                    or name.parts[0] != root
                    or not (f.isdir() or f.isfile())
                ):
                    raise ValueError(f"Unexpected path {name!s}")
                if f.isdir():
                    continue
                if f.offset_data + f.size > self.marker["bytes"]:
                    raise ValueError("Truncated tar member")
                if name.suffix != ".gkyl":
                    skipped.append([str(name), f.size])
                    continue
                if restart and name.name.startswith("tcv_miller_scan-"):
                    key = name.stem.removeprefix("tcv_miller_scan-")
                    if (
                        f.name != f"{root}/tcv_miller_scan-{key}.gkyl"
                        or f.type != tarfile.REGTYPE
                        or f.issparse()
                        or f.linkname
                        or (key, None) not in self.entries
                        or key in alternates
                        or f.size != self.entries[key, None][1]
                    ):
                        raise ValueError("Unexpected unlabelled geometry member")
                    alternates[key] = (f.offset_data, f.size)
                    skipped.append([str(name), f.size])
                    continue
                if (
                    not name.name.startswith(root + "-")
                    or len(name.parts) != 2
                    or not 1 <= f.size <= 1024**3
                ):
                    raise ValueError(f"Wrong run or unsupported member: {name}")
                token = name.stem.removeprefix(root + "-")
                match = re.fullmatch(r"([A-Za-z0-9_]+?)_(\d+)", token)
                key, frame = (match[1], int(match[2])) if match else (token, None)
                if not re.fullmatch(r"[A-Za-z0-9_]+", key) or (key, frame) in self.entries:
                    raise ValueError(f"Unexpected/duplicate member: {name}")
                self.entries[key, frame] = (f.offset_data, f.size)
                h = header(self.read_at(f.offset_data, min(68000, f.size)))
                layout = describe(h)
                if self.layouts.setdefault(key, layout) != layout:
                    raise ValueError(f"Layout changed: {name}")
                revision = h.meta.get("Git_commit_hash")
                if frame is None:
                    self.unframed_revisions[key] = revision
                else:
                    if revision not in REVISIONS:
                        raise ValueError(f"Unknown frame revision: {name}")
                    if self.revisions.setdefault(frame, revision) != revision:
                        raise ValueError(f"Conflicting revisions at frame {frame}: {name}")
                    if h.kind == 2 or h.meta.get("frame") != frame:
                        raise ValueError(f"Native frame mismatch: {name}")
                    self.clocks[key][frame] = h.meta["time"]
            end = tar.offset
        self.fd.seek(end)
        padding = self.marker["bytes"] - end
        if (
            padding < tarfile.BLOCKSIZE
            or padding % tarfile.BLOCKSIZE
            or any(any(chunk) for chunk in iter(lambda: self.fd.read(1 << 20), b""))
        ):
            raise ValueError("Unexpected trailing archive content")
        self.skipped = skipped
        self.overhangs = self.check_restart(alternates) if restart else {}

    def check_restart(self, alternates):
        """Only validation 00255. Audit static copies and the four-to-two rank transition."""
        static = {k for k, frame in self.entries if frame is None and self.layouts[k]["type"] != 2}
        if len(static) != 62 or static != set(alternates):
            raise ValueError("Unexpected alternate geometry set")
        changes = {}
        for (key, frame), (offset, size) in self.entries.items():
            if frame is None and key in static:
                other = self.read_at(*alternates[key])
                if self.layouts[key]["type"] == 1:
                    if self.read_at(offset, size) != other:
                        raise ValueError("Conflicting single-range geometry")
                    validate(other, header(other))
                    continue
            elif frame in (325, 326):
                # 320–324 used four ranks. Compare layout and extent, NOT values across time.
                other = self.read_at(*self.entries[key, 320])
            else:
                continue
            end = two_rank_extent(self.read_at(offset, size), other, static=frame is None)
            self.entries[key, frame] = offset, end
            changes[key if frame is None else f"{key}_{frame}"] = size - end
        if Counter(changes.values()) != {112: 99, 176: 6}:
            raise ValueError("Unexpected restart support")
        return changes

    def inventory(self):
        return {
            "source": self.row,
            "capture": self.marker,
            "other_members": self.skipped,
            **({"mpi_overhang_bytes": self.overhangs} if self.overhangs else {}),
            "layouts": self.layouts,
            "frame_revision": self.revisions,
            "unframed_header_revision": self.unframed_revisions,
            "counts": Counter(k for k, _ in self.entries),
            "time_s": self.clocks,
        }

    def read(self, key, frame=None):
        offset, size = self.entries[key, frame]
        raw = self.read_at(offset, size)
        if len(raw) != size:
            raise ValueError("Short read")
        h, axes, v = decode(raw, self.temp)
        rev = self.unframed_revisions[key] if frame is None else self.revisions[frame]
        if (
            describe(h) != self.layouts[key]
            or h.meta.get("Git_commit_hash") != rev
            or frame is not None
            and (frame, h.meta["time"]) != (h.meta["frame"], self.clocks[key][frame])
        ):
            raise ValueError("Metadata changed after indexing")
        return axes, v

    def check(self):
        revisions = [self.revisions[i] for i in sorted(self.revisions)]
        if revisions != sorted(revisions, key=REVISIONS.index):
            raise ValueError("Unexpected solver revision reversal")
        times = common(self.clocks, REQUIRED)
        kinetic = common(self.clocks, SPECIES)
        both = common(self.clocks, REQUIRED + SPECIES)
        if not both:
            raise ValueError("No simultaneous snapshots")
        layout = self.layouts["field"]
        cells = layout["cells"]
        if cells not in ([32, 24, 16], [36, 24, 16]):
            raise ValueError("Unexpected spatial resolution")
        for key in REQUIRED + SPECIES:
            dims = [12, 8] if key in SPECIES else []
            item = self.layouts[key]
            if (
                item["cells"] != cells + dims
                or item["order"] != 1
                or item["basis"] != ("gkhybrid" if dims else "serendipity")
                or any(item[k][:3] != layout[k] for k in ("lower", "upper"))
            ):
                raise ValueError(f"Unexpected basis or grid: {key}")
        missing = {
            k: sorted(set(times) - set(v))
            for k, v in self.clocks.items()
            if k not in SPECIES and not k.endswith("_source")
        }
        incomplete = sorted(set.union(*(set(self.clocks[k]) for k in REQUIRED)) - times.keys())
        return (
            times,
            kinetic,
            {
                "core": timing(times, 1),
                "revision_start_frames": {
                    r: min(i for i, v in self.revisions.items() if v == r) for r in set(revisions)
                },
                "kinetic": timing(kinetic, None),
                "incomplete_core": incomplete,
                "missing_by_field": missing,
                "noncoincident_kinetic": sorted(
                    set.union(*(set(self.clocks[k]) for k in SPECIES)) - both.keys()
                ),
            },
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    os.umask(0o077)
    with Archive(args.path) as a:
        atomic(args.output, a.inventory())
        print(json.dumps(a.check()[-1], indent=2))
