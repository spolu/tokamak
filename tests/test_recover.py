import hashlib
import json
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
    rc.recover(sid, tmp_path, old, prefix)
    assert (tmp_path / f"{sid}.tar").read_bytes() == data
    meta = json.loads((tmp_path / f"{sid}.json").read_text())
    assert meta["sha256"] == hashlib.sha256(data).hexdigest()
    assert meta["recovery"]["verified_response_start"] == (1536 if status == 206 else 0)
    with pytest.raises(ValueError):
        rc.recover(sid, tmp_path, old, prefix)
    assert len(calls) == 1
