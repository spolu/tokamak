import hashlib
import json
import tarfile

import pytest

from e0 import catalog
from e0.manifest import PIN

NAME = "/tmp/HTAR_CF_CHK_123_456"
SIGNATURE = b"HTAR_INX\0\0\0\1"
MEMBER = tarfile.TarInfo("gkeyll_tcv_miller_scan_00222/note")
MEMBER.size = 512
DATA = MEMBER.tobuf() + b"x" * 512


def footer(name=NAME, size=256, kind=tarfile.REGTYPE):
    header = tarfile.TarInfo(name)
    header.size = size
    header.type = kind
    return header.tobuf() + SIGNATURE.ljust(1024, b"\0")


def setup(monkeypatch, path, data, cut=0):
    monkeypatch.setattr(
        catalog,
        "capture_row",
        lambda sid, extension, validation: {"id": sid, "listed_bytes": len(data)},
    )
    path.write_bytes(data[cut:])
    path.with_suffix(".json").write_text(
        json.dumps(
            {
                "id": "00222",
                "manifest_sha256": PIN,
                "bytes": len(data),
                "sha256": hashlib.sha256(data).hexdigest(),
                "prefix_bytes": cut,
            }
        )
    )


@pytest.mark.parametrize("cut", [0, 3, 512, 837, 1135, 1742, 2048])
def test_read_through_tar_split(tmp_path, monkeypatch, cut):
    data = DATA + footer()
    path = tmp_path / ("00222.suffix" if cut else "00222.tar")
    setup(monkeypatch, path, data, cut)
    prefix = tmp_path / "00222.part" if cut else None
    if prefix:
        prefix.write_bytes(data[:cut])
        with pytest.raises(ValueError, match="verified"), catalog.Archive(path):
            pass
    with catalog.Archive(path, prefix=prefix) as a:
        assert a.skipped == [[MEMBER.name, 512], ["htar consistency record", 256]]
        assert a.read_at(100, 1600) == data[100:1700]
        assert a.read_at(512, 512) == b"x" * 512
    if prefix:
        assert prefix.read_bytes() == data[:cut]
        prefix.write_bytes(b"!" + data[1:cut])
        with pytest.raises(ValueError, match="verified"), catalog.Archive(path, prefix=prefix):
            pass


@pytest.mark.parametrize(
    "tail",
    [
        footer(name="/tmp/other"),
        footer(name="/tmp/../tmp/HTAR_CF_CHK_1_2"),
        footer(size=255),
        footer(kind=tarfile.SYMTYPE),
        footer() + bytes(512),
        footer() + footer(),
        footer().replace(SIGNATURE, b"x" * len(SIGNATURE)),
        footer()[:-513] + b"!" + bytes(512),
    ],
)
def test_no_other_absolute_paths_or_bad_metadata(tmp_path, monkeypatch, tail):
    path = tmp_path / "00222.tar"
    setup(monkeypatch, path, DATA + tail)
    with pytest.raises(ValueError, match="htar|Unexpected path"), catalog.Archive(path):
        pass
