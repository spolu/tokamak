"""Synthetic Gkeyll members in truncated uncompressed tar archives."""

import io
import struct
import tarfile

import msgpack
import pytest

from e0 import prefix
from e0.catalog import REVISIONS

ROOT = "gkeyll_tcv_miller_scan_00220"


def member(tar, key, i, *, drift=0.0, rev=REVISIONS[0], nx=36):
    info = msgpack.packb(
        {
            "frame": i,
            "time": 2e-6 * i + drift,
            "polyOrder": 1,
            "basisType": "serendipity",
            "Git_commit_hash": rev,
        }
    )
    lead = struct.pack("<5s3Q", b"gkyl0", 1, 1, len(info)) + info
    cells = nx * 24 * 16
    data = (
        lead + struct.pack("<5Q6d2Q", 2, 3, nx, 24, 16, 0, 0, 0, 1, 1, 1, 64, cells) + bytes(64 * cells)
    )
    entry = tarfile.TarInfo(f"{ROOT}/{ROOT}-{key}_{i}.gkyl")
    entry.size = len(data)
    tar.addfile(entry, io.BytesIO(data))
    return tar.offset - (-len(data) % 512)


def test_member_boundary_and_gaps(tmp_path):
    path = tmp_path / "00220.part"
    with tarfile.open(path, "w") as tar:
        for k in prefix.MOMENTS:
            for i in [3, 1, 0]:
                member(tar, k, i)
        member(tar, "field", 3)
        member(tar, "field", 0)
        before = tar.offset
        end = member(tar, "field", 1)

    def cut(length):
        with path.open("r+b") as f:
            f.truncate(length)
        stamp = path.stat().st_mtime_ns
        result = prefix.inventory(path)
        assert path.stat().st_mtime_ns == stamp and result["bytes"] == length
        assert result["header_only"] and not path.with_suffix(".json").exists()
        return result

    full = cut(end)
    assert full["common_frames"]["moment9"] == [0, 1, 3]
    assert full["moment9_spans_inclusive"] == [[0, 1], [3, 3]]
    assert not full["common_frames"]["core"] and not full["common_frames"]["kinetic"]
    partial = cut(end - 1)
    assert partial["interrupted_member"].endswith("field_1.gkyl")
    assert partial["members"]["field"] == 2
    assert partial["common_frames"]["electron4"] == [0, 1, 3]
    assert partial["common_frames"]["moment9"] == [0, 3]
    assert cut(before + 120)["moment9_spans_inclusive"] == [[0, 0], [3, 3]]
    assert not cut(0)["members"]


@pytest.mark.parametrize(
    "change, message",
    [({"rev": REVISIONS[1]}, "metadata"), ({"nx": 32}, "layout"), ({"drift": 2e-9}, "disagree")],
)
def test_no_cross_field_substitution(tmp_path, change, message):
    path = tmp_path / "00220.part"
    with tarfile.open(path, "w") as tar:
        for k in prefix.GROUPS["electron4"]:
            member(tar, k, 0, **(change if k == "elc_M1" else {}))
    with pytest.raises(ValueError, match=message):
        prefix.inventory(path)


def test_prefix_not_a_capture(tmp_path):
    path = tmp_path / "00220.part"
    with tarfile.open(path, "w") as tar:
        member(tar, "field", 0)
        member(tar, "field", 0)
    with pytest.raises(ValueError, match="duplicate"):
        prefix.inventory(path)
    with pytest.raises(ValueError, match="admitted"):
        prefix.inventory(tmp_path / "00036.part")
    with pytest.raises(ValueError, match="capture size"):
        prefix.inventory(path.rename(path.with_suffix(".tar")))
