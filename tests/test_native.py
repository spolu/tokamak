import io
import struct
import tarfile

import msgpack
import numpy as np
import pytest
from numpy.testing import assert_array_equal

from e0.native import decode, header, inspect, validate


def start(kind=3, real=2):
    meta = msgpack.packb({"frame": 42, "time": 84e-6, "polyOrder": 1, "basisType": "serendipity"})
    return struct.pack("<5sQQQ", b"gkyl0", 1, kind, len(meta)) + meta + struct.pack("<Q", real)


def sample(kind=3):
    data = np.arange(128, dtype="<f8").reshape(4, 2, 2, 8)
    lead = start(kind) + struct.pack("<4Q6d2Q", 3, 4, 2, 2, 0.0, 0.0, 0.0, 1.0, 2.0, 3.0, 64, 16)
    if kind == 1:
        return lead + data.tobytes(), data
    return lead + struct.pack("<Q", 2) + b"".join(
        struct.pack("<7Q", i + 1, 1, 1, i + 2, 2, 2, 8) + data[i : i + 2].tobytes() for i in [2, 0]
    ), data


@pytest.mark.parametrize("kind", [1, 3])
def test_pg_decode(kind):
    raw, expected = sample(kind)
    h, grid, data = decode(raw)
    assert h.components == 8 and h.dtype == "<f8" and h.meta["frame"] == 42
    assert h.cells == (4, 2, 2)
    assert_array_equal(grid[0], np.arange(5) / 4)
    assert_array_equal(data, expected)
    for broken in (raw[:-8], raw + b"0"):
        with pytest.raises(ValueError):
            validate(broken, h)


def test_no_overlap():
    raw, _ = sample()
    h = header(raw)
    overlap = raw.replace(
        struct.pack("<7Q", 1, 1, 1, 2, 2, 2, 8), struct.pack("<7Q", 2, 1, 1, 3, 2, 2, 8)
    )
    with pytest.raises(ValueError, match="Overlapping"):
        validate(overlap, h)


def test_series():
    raw = b"".join(start(2) + struct.pack("<QQ6d", 16, 2, i, i + 1, 10, i, 10, i + 1) for i in (0, 2))
    h, grid, data = decode(raw)
    assert h.kind == 2
    assert_array_equal(grid[0], np.arange(4))
    assert_array_equal(data[:, 1], np.arange(4))


def test_unsafe_tar(tmp_path):
    path = tmp_path / "00192.tar"
    with tarfile.open(path, "w") as f:
        member = tarfile.TarInfo("../out")
        member.size = 3
        f.addfile(member, io.BytesIO(b"foo"))
    with pytest.raises(ValueError, match="Unsafe"):
        inspect(path, full=True)
    with pytest.raises(ValueError, match="admitted"):
        inspect(tmp_path / "00008.tar")
