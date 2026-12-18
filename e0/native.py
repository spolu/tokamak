"""Read bounded tar members as postgkyl data, never unpack archive paths."""

import argparse
import json
import math
import re
import struct
import tarfile
import tempfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

import msgpack
import numpy as np

from e0.manifest import admission


@dataclass(frozen=True)
class Header:
    kind: int
    meta: dict
    dtype: str
    cells: tuple
    lower: tuple
    upper: tuple
    components: int
    offset: int


def header(raw):
    magic, version, kind, length = struct.unpack_from("<5sQQQ", raw)
    if magic != b"gkyl0" or version != 1 or kind not in (1, 2, 3) or length > 65536:
        raise ValueError("Not a supported Gkeyll v1 array")
    offset = 29 + length
    meta = msgpack.unpackb(raw[29:offset]) if length else {}
    if not isinstance(meta, dict):
        raise TypeError("Unexpected metadata")
    real, dim = struct.unpack_from("<QQ", raw, offset)
    offset += 16
    if real not in (1, 2):
        raise ValueError("Unknown numeric type")
    width = 4 if real == 1 else 8
    dtype = f"<f{width}"
    if kind == 2:
        if not 0 < dim <= 4096 or dim % width:
            raise ValueError("Invalid series element size")
        return Header(kind, meta, dtype, (), (), (), dim // width, offset)
    if not 1 <= dim <= 5:
        raise ValueError("Unexpected rank")
    cells = struct.unpack_from(f"<{dim}Q", raw, offset)
    offset += 8 * dim
    bounds = struct.unpack_from(f"<{2 * dim}" + ("f" if real == 1 else "d"), raw, offset)
    offset += 2 * dim * width
    lower, upper = bounds[:dim], bounds[dim:]
    stride, size = struct.unpack_from("<QQ", raw, offset)
    offset += 16
    if not (
        0 < size == math.prod(cells)
        and 0 < stride <= 4096
        and stride % width == 0
        and size * stride <= 1024**3
        and all(math.isfinite(a + b) and a < b for a, b in zip(lower, upper, strict=True))
    ):
        raise ValueError("Invalid Gkeyll grid, bounds or component count")
    return Header(kind, meta, dtype, cells, lower, upper, stride // width, offset)


def validate(raw, h):
    """Reject truncated data or overlapping/disjoint gaps before the library fills zeros."""
    offset = h.offset
    width = np.dtype(h.dtype).itemsize
    if h.kind == 2:
        while offset < len(raw):
            (count,) = struct.unpack_from("<Q", raw, offset)
            offset += 8 + count * (8 + h.components * width)
            if offset >= len(raw):
                break
            second = header(memoryview(raw)[offset:])
            if (second.kind, second.dtype, second.components) != (2, h.dtype, h.components):
                raise ValueError("Series layout changed")
            offset += second.offset
    elif h.kind == 1:
        offset += math.prod(h.cells) * h.components * width
    else:
        (parts,) = struct.unpack_from("<Q", raw, offset)
        offset += 8
        if not 1 <= parts <= 4096:
            raise ValueError("Invalid MPI range count")
        dim = len(h.cells)
        boxes = []
        total = 0
        for _ in range(parts):
            row = struct.unpack_from(f"<{2 * dim + 1}Q", raw, offset)
            offset += 8 * len(row)
            lo, hi, count = row[:dim], row[dim:-1], row[-1]
            if not all(
                1 <= a <= b <= c for a, b, c in zip(lo, hi, h.cells, strict=True)
            ) or count != math.prod(b - a + 1 for a, b in zip(lo, hi, strict=True)):
                raise ValueError("Bad MPI subrange")
            for left, right in boxes:
                if all(a <= d and c <= b for a, b, c, d in zip(lo, hi, left, right, strict=True)):
                    raise ValueError("Overlapping MPI ranges")
            boxes.append((lo, hi))
            total += count
            offset += count * h.components * width
        if total != math.prod(h.cells):
            raise ValueError("Missing MPI ranges")
    if offset != len(raw):
        raise ValueError("Unexpected member length")


def decode(raw, temp=None):
    from postgkyl import GData

    h = header(raw)
    validate(raw, h)
    with tempfile.NamedTemporaryFile(suffix=".gkyl", dir=temp) as f:
        f.write(raw)
        f.flush()
        g = GData(f.name, reader_name="gkyl")
        data = g.get_values()
        grid = g.get_grid()
    if h.kind != 2:
        if data.shape != h.cells + (h.components,) or len(grid) != len(h.cells):
            raise ValueError("Unexpected postgkyl component layout")
        for axis, n, lo, hi in zip(grid, h.cells, h.lower, h.upper, strict=True):
            if not np.allclose(axis, np.linspace(lo, hi, n + 1), atol=1e-14, rtol=1e-9):
                raise ValueError("Grid mismatch")
    elif data.shape != (len(grid[0]), h.components):
        raise ValueError("Time series mismatch")
    if not np.isfinite(data).all():
        raise ValueError("Nonfinite native data")
    return h, grid, data


def htar_footer(entry, stream, size):
    """Recognize only the final htar consistency record. Never open its supplied path."""
    if not re.fullmatch(r"/tmp/HTAR_CF_CHK_[0-9]+_[0-9]+", entry.name):
        return False
    if (
        entry.type != tarfile.REGTYPE
        or entry.issparse()
        or entry.linkname
        or entry.size != 256
        or entry.offset != size - 1536
        or entry.offset_data != size - 1024
    ):
        raise ValueError("Unexpected htar metadata")
    pos = stream.tell()
    stream.seek(entry.offset_data)
    tail = stream.read(1024)
    stream.seek(pos)
    if not tail.startswith(b"HTAR_INX\x00\x00\x00\x01") or tail[256:] != bytes(768):
        raise ValueError("Invalid htar metadata or padding")
    return True


def inspect(path, limit=100, full=False):
    """Small read-only prefix probe while HPSS streams. No partial data accepted for export."""
    if path.suffix not in (".part", ".tar") or (full and path.suffix != ".tar"):
        raise ValueError("Not a captured archive")
    admission(path.stem)
    size = path.stat().st_size
    if size < 512:
        raise ValueError("Waiting for first header")
    counts = Counter()
    prefixes = {}
    with tarfile.open(path, "r:") as tar:
        for entry in tar:
            if entry.offset_data + entry.size > size:
                break
            if htar_footer(entry, tar.fileobj, size):
                continue
            name = PurePosixPath(entry.name)
            if name.is_absolute() or ".." in name.parts or not (entry.isfile() or entry.isdir()):
                raise ValueError("Unsafe archive member")
            if entry.isdir():
                continue
            tag = name.stem.rsplit("_", 1)
            key = tag[0] if tag[-1].isdigit() else name.stem
            counts[key] += 1
            if key not in prefixes:
                item = {"name": entry.name, "bytes": entry.size}
                if name.suffix == ".gkyl" and entry.size:
                    raw = tar.extractfile(entry).read(68000)
                    h = header(raw)
                    item["header"] = vars(h)
                prefixes[key] = item
            if not full and (
                sum(counts.values()) >= limit or entry.offset_data + entry.size + 1024 > size
            ):
                break
    return {"size": size, "counts": counts, "samples": prefixes}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--full", action="store_true")
    args = parser.parse_args()
    print(json.dumps(inspect(args.path, args.limit, args.full), indent=2))
