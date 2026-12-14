import io
import json
import tarfile
from pathlib import Path

import pytest

from e0 import manifest as m
from e0.fetch import copy


def test_frozen_scan():
    rows = m.runs()
    report = json.loads(Path("results/E0/splits.json").read_text())
    assert m.PIN == report["manifest_sha256"]
    subsets = report["subsets"]
    assert [r["id"] for r in rows if r["geometry_first_train_size"] == 8] == list(m.PILOT)
    prior = set()
    for n in m.LADDER:
        keys = set(subsets[f"train{n}"]["ids"])
        assert prior < keys and len(keys) == n
        assert keys == {r["id"] for r in rows if 0 < r["geometry_first_train_size"] <= n}
        prior = keys
    valid = set(subsets["select"]["ids"])
    sealed = set(subsets["test"]["ids"])
    assert len(valid) == len(sealed) == 16
    assert len(sealed | valid | prior) == 256
    assert sum(r["listed_bytes"] for r in rows if r["geometry_role"] != "test") == 72_811_415_675_392
    assert m.admission("00179", pilot=False)["size_flag"]
    for sid in sealed | {"", "192", "00256"}:
        with pytest.raises(ValueError):
            m.admission(sid, pilot=False)
    for sid in valid | prior:
        if sid not in m.PILOT:
            with pytest.raises(ValueError):
                m.admission(sid)
        else:
            assert m.admission(sid)["geometry_role"] == "fit"


def test_tampering(tmp_path, monkeypatch):
    path = tmp_path / "manifest.json"
    path.write_text(m.PATH.read_text().replace("00192", "00196"))
    monkeypatch.setattr(m, "PATH", path)
    with pytest.raises(ValueError, match="Unrecognized"):
        m.admission("00192")


def test_capture(tmp_path):
    payload = tarfile.TarInfo("scan/").tobuf() + bytes(1024)
    dst = tmp_path / "copy"
    with dst.open("wb") as f:
        assert copy(io.BytesIO(payload), f, len(payload)) == m.digest(dst)
    for data in (b"<html>error", payload[:-512], payload + b"0"):
        with dst.open("wb") as f, pytest.raises((ValueError, tarfile.HeaderError)):
            copy(io.BytesIO(data), f, len(payload))
