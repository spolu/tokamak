"""Read-only member inventory of a fixed pilot cut, never a capture or export."""

import argparse
import json
import math
import os
import re
import tarfile
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath

from e0.catalog import REQUIRED, REVISIONS, SPECIES, STEP, common, describe
from e0.manifest import PIN, admission
from e0.native import header, htar_footer

MOMENTS = tuple(s + "_" + m for m in ("M0", "M1", "M2par", "M2perp") for s in SPECIES)
GROUPS = {
    "electron4": MOMENTS[::2],
    "ion4": MOMENTS[1::2],
    "moment9": (*MOMENTS, "field"),
    "core": REQUIRED,
    "kinetic": SPECIES,
}


def _spans(frames):
    spans = []
    for i in sorted(frames):
        if spans and i == spans[-1][1] + 1:
            spans[-1][1] = i
        else:
            spans.append([i, i])
    return spans


def _support(clocks, layouts, keys):
    if any(not clocks.get(k) for k in keys):
        return []
    grid = layouts[keys[0]]
    for key in keys:
        item = layouts[key]
        kinetic = key in SPECIES
        if (
            item["cells"][:3] not in ([32, 24, 16], [36, 24, 16])
            or item["cells"][3:] != ([12, 8] if kinetic else [])
            or any(item[k][:3] != grid[k][:3] for k in ("cells", "lower", "upper"))
            or item["basis"] != ("gkhybrid" if kinetic else "serendipity")
            or item["order"] != 1
            or item["components"] != (48 if kinetic else 32 if key in REQUIRED[1:] else 8)
        ):
            raise ValueError(f"Unexpected pilot layout: {key}")
    return sorted(common(clocks, keys))


def inventory(path):
    path = Path(path)
    sid = path.stem
    size = admission(sid)["listed_bytes"]
    if path.is_symlink() or not path.is_file() or path.suffix not in (".part", ".tar"):
        raise ValueError("Expected a regular pilot file")
    root = "gkeyll_tcv_miller_scan_" + sid
    counts = Counter()
    seen = set()
    clocks = defaultdict(dict)
    revisions = {}
    layouts = {}
    cut = None
    with path.open("rb") as src:
        initial = os.fstat(src.fileno())
        limit = initial.st_size
        if limit > size or (path.suffix == ".tar" and limit != size):
            raise ValueError("Wrong capture size")
        if limit >= 512:
            with tarfile.open(fileobj=src, mode="r:") as tar:
                while tar.offset + 512 <= limit or tar.firstmember is not None:
                    entry = tar.next()
                    if entry is None:
                        break
                    if limit == size and htar_footer(entry, src, size):
                        continue
                    name = PurePosixPath(entry.name)
                    if (
                        name.is_absolute()
                        or ".." in name.parts
                        or not name.parts
                        or name.parts[0] != root
                        or not (entry.isdir() or entry.isreg())
                        or entry.issparse()
                        or entry.size < 0
                        or name in seen
                    ):
                        raise ValueError("Unsafe or duplicate tar member")
                    seen.add(name)
                    if entry.offset_data + entry.size > limit:
                        cut = name.name
                        break
                    if entry.isdir() or name.suffix != ".gkyl":
                        continue
                    if (
                        len(name.parts) != 2
                        or not name.stem.startswith(root + "-")
                        or not 1 <= entry.size <= 1024**3
                    ):
                        raise ValueError("Unexpected pilot member")
                    token = name.stem.removeprefix(root + "-")
                    match = re.fullmatch(r"([A-Za-z0-9_]+?)_(\d+)", token)
                    key = match[1] if match else token
                    h = header(os.pread(src.fileno(), min(68000, entry.size), entry.offset_data))
                    layout = describe(h)
                    if layouts.setdefault(key, layout) != layout:
                        raise ValueError(f"Layout changed: {key}")
                    counts[key] += 1
                    if not match:
                        continue
                    i = int(match[2])
                    rev = h.meta.get("Git_commit_hash")
                    t = h.meta.get("time")
                    if (
                        h.kind == 2
                        or not 0 <= i <= 10000
                        or h.meta.get("frame") != i
                        or i in clocks[key]
                        or rev not in REVISIONS
                        or revisions.setdefault(i, rev) != rev
                        or not isinstance(t, (float, int))
                        or not math.isfinite(t)
                        or abs(t - i * STEP) > 100e-9
                    ):
                        raise ValueError(f"Frame metadata mismatch: {token}")
                    clocks[key][i] = t
        final = path.stat()
        if not os.path.samestat(initial, final) or (limit, initial.st_mtime_ns) != (
            final.st_size,
            final.st_mtime_ns,
        ):
            raise ValueError("Cut changed during inventory")
    history = [revisions[i] for i in sorted(revisions)]
    if history != sorted(history, key=REVISIONS.index):
        raise ValueError("Solver revision reversal")
    groups = {k: _support(clocks, layouts, keys) for k, keys in GROUPS.items()}
    return {
        "id": sid,
        "manifest": PIN,
        "bytes": limit,
        "header_only": True,
        "interrupted_member": cut,
        "members": counts,
        "layouts": layouts,
        "frame_revision": revisions,
        "time_s": clocks,
        "common_frames": groups,
        "moment9_spans_inclusive": _spans(groups["moment9"]),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    print(json.dumps(inventory(parser.parse_args().path), allow_nan=False, sort_keys=True))
