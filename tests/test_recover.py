import hashlib
import io
import json
import random
import tarfile
from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from e0 import recover as rc
from e0.recover import append, hash_region, response_start


def reply(status, **headers):
    return SimpleNamespace(status_code=status, headers=headers)


def test_ranges():
    assert response_start(reply(200), 3, 10) == 0
    assert response_start(reply(206, **{"Content-Range": "bytes 3-9/10"}), 3, 10) == 3
    for r in [
        reply(302),
        reply(416),
        reply(206),
        reply(206, **{"Content-Range": "bytes 4-9/10"}),
        reply(200, **{"Content-Length": "9"}),
        reply(200, **{"Content-Encoding": "br"}),
    ]:
        with pytest.raises(ValueError):
            response_start(r, 3, 10)


@pytest.mark.parametrize("pos", [0, 2])
def test_overlap(tmp_path, pos):
    p = tmp_path / "capture"
    data = b"abcdefghij"
    p.write_bytes(data[:6])
    with p.open("r+b") as f:
        h = append(f, [data[pos:5], data[5:9], data[9:]], pos, 6, 10)
        replay = hashlib.sha256()
        hash_region(f.fileno(), pos, 10, replay)
        assert h == hashlib.sha256(data[pos:]).digest() == replay.digest()
    assert p.read_bytes() == data


def test_reject_wrong_file(tmp_path):
    p = tmp_path / "capture"
    p.write_bytes(b"abcdef")
    with p.open("r+b") as f, pytest.raises(ValueError, match="Gateway returned HTML"):
        append(f, [b"<html>"], 0, 6, 10)
    for chunks in [[b"ab", b"cxe", b"fghij"], [b"abcdefghijk"], [b"abc"]]:
        with p.open("r+b") as f, pytest.raises(ValueError):
            append(f, chunks, 0, 6, 10)
        assert p.read_bytes() == b"abcdef"


@pytest.mark.parametrize("status", [200, 206])
def test_one_get(tmp_path, monkeypatch, status):
    monkeypatch.setattr(rc, "OVERLAP", 512)
    monkeypatch.setattr(rc.shutil, "disk_usage", lambda _: SimpleNamespace(free=10**10))
    sid = "00192"
    head = tarfile.TarInfo(f"gkeyll_tcv_miller_scan_{sid}")
    head.type = tarfile.DIRTYPE
    data = head.tobuf() + bytes(4096)
    monkeypatch.setattr(
        rc, "admission", lambda _: {"listed_bytes": len(data), "archive": "https://invalid.invalid/"}
    )
    old = 2160
    partial = tmp_path / f"{sid}.part"
    partial.write_bytes(data[:old])
    calls = []

    def get(url, **kwargs):
        calls.append(url)
        assert kwargs["headers"]["Range"] == "bytes=1536-" and not kwargs["allow_redirects"]
        response = reply(status)
        if status == 206:
            response.headers["Content-Range"] = "bytes 1536-4607/4608"
        pos = 1536 if status == 206 else 0
        response.iter_content = lambda chunk_size: [data[pos:2240], data[2240:]]
        return nullcontext(response)

    monkeypatch.setattr(rc.requests, "get", get)
    prefix = hashlib.sha256(data[:old]).hexdigest()
    with pytest.raises(OSError, match="since inspection"):
        rc.recover(sid, tmp_path, old, "0" * 64)
    assert not calls
    rc.recover(sid, tmp_path, old, prefix, require_range=status == 206)
    assert (tmp_path / f"{sid}.tar").read_bytes() == data
    meta = json.loads((tmp_path / f"{sid}.json").read_text())
    assert meta["sha256"] == hashlib.sha256(data).hexdigest()
    assert meta["recovery"]["verified_response_start"] == (1536 if status == 206 else 0)
    with pytest.raises(ValueError):
        rc.recover(sid, tmp_path, old, prefix)
    assert len(calls) == 1


def test_refuse_replay_before_read(tmp_path, monkeypatch):
    monkeypatch.setattr(rc, "OVERLAP", 512)
    monkeypatch.setattr(rc.shutil, "disk_usage", lambda _: SimpleNamespace(free=10**10))
    monkeypatch.setattr(
        rc, "admission", lambda _: {"listed_bytes": 4096, "archive": "https://invalid.invalid/"}
    )
    monkeypatch.setattr(rc.requests, "get", lambda *a, **kw: nullcontext(reply(200)))  # No body reader.
    data = tarfile.TarInfo("gkeyll_tcv_miller_scan_00220").tobuf() + bytes(1024)
    partial = tmp_path / "00220.part"
    partial.write_bytes(data)
    with pytest.raises(ValueError, match="refusing replay"):
        rc.recover("00220", tmp_path, len(data), hashlib.sha256(data).hexdigest(), require_range=True)
    assert partial.read_bytes() == data


@pytest.mark.parametrize(
    "saved,offset,length",
    [
        (178_324_299_154, 178_315_910_144, 19_428_890_112),
        (197_021_824_764, 197_013_435_904, 731_364_352),
    ],
)
def test_real_tail_plan(saved, offset, length):
    assert rc.tail_offset(saved) == offset
    assert rc.admission("00220")["listed_bytes"] - offset == length
    assert (8 << 20) <= saved - offset < (8 << 20) + 512
    with pytest.raises(ValueError, match="Not enough"):
        rc.tail_offset(rc.OVERLAP)


@pytest.mark.parametrize("extra,blocks", [(252, 1), (402, 2)])
def test_offline_resume_non_aligned_checkpoint(tmp_path, monkeypatch, extra, blocks):
    # Exercise multiple real 4 MiB blocks, including the block straddling the cut.
    sid = "00220"
    root = f"gkeyll_tcv_miller_scan_{sid}"
    payload = random.Random(42).randbytes(11 << 20)
    stream = io.BytesIO()
    with tarfile.open(fileobj=stream, mode="w") as archive:
        head = tarfile.TarInfo(root)
        head.type = tarfile.DIRTYPE
        archive.addfile(head)
        member = tarfile.TarInfo(root + "/synthetic")
        member.size = len(payload)
        archive.addfile(member, io.BytesIO(payload))
        end = archive.offset
    data = stream.getvalue()[: end + blocks * tarfile.BLOCKSIZE]
    previous = (9 << 20) + extra
    offset = rc.tail_offset(previous)
    assert offset == 1 << 20
    prefix, suffix = data[:previous], data[offset:]
    partial = tmp_path / f"{sid}.part"
    partial.write_bytes(prefix)
    tail = tmp_path / "source.tail"
    monkeypatch.setattr(rc.shutil, "disk_usage", lambda _: SimpleNamespace(free=10**10))
    monkeypatch.setattr(rc, "admission", lambda _: {"listed_bytes": len(data)})
    monkeypatch.setattr(rc.requests, "get", lambda *a, **kw: pytest.fail("Unexpected network request"))
    args = sid, tmp_path, previous, hashlib.sha256(prefix).hexdigest()
    good = hashlib.sha256(suffix).hexdigest()
    for blob, error in [
        (suffix[1:], "length"),
        (suffix[:-1] + b"!", "ending"),
        (suffix[: rc.OVERLAP] + b"!" * extra + suffix[rc.OVERLAP + extra :], "differs"),
    ]:
        tail.write_bytes(blob)
        with pytest.raises(ValueError, match=error):
            rc.recover(*args, staged_tail=(tail, hashlib.sha256(blob).hexdigest()))
        assert partial.read_bytes() == prefix
    tail.write_bytes(suffix)
    with pytest.raises(ValueError, match="checksum"):
        rc.recover(*args, staged_tail=(tail, "0" * 64))
    assert partial.read_bytes() == prefix and not (tmp_path / f"{sid}.json").exists()
    rc.recover(*args, staged_tail=(tail, good))
    result = tmp_path / f"{sid}.tar"
    assert not partial.exists() and tail.read_bytes() == suffix and result.read_bytes() == data
    with tarfile.open(result) as restored:
        assert restored.extractfile(member.name).read() == payload
    meta = json.loads(result.with_suffix(".json").read_text())
    assert meta["sha256"] == hashlib.sha256(data).hexdigest()
    assert meta["recovery"]["staged_tail_sha256"] == good
    assert meta["recovery"]["verified_response_start"] == offset
    with pytest.raises(ValueError, match="Inspect capture"):
        rc.recover(*args, staged_tail=(tail, good))
