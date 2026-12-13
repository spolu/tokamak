"""M-0 source controls, manufactured archives only."""

from pathlib import Path

import numpy as np
import pytest
from numcodecs import Blosc


@pytest.fixture
def data(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import m_data

    monkeypatch.setattr(m_data, "CACHE", tmp_path)
    return m_data


def test_restricted_membership(data):
    m = {"train": list(range(150)), "val": [150, 151]}
    assert data.members(m, "development") == list(range(20))
    assert data.members(m, "audit") == list(range(20, 100))
    assert not set(data.members(m, "train")) & set(data.members(m, "validation"))
    with pytest.raises(ValueError):
        data.members(m, "test")


def test_decoding_and_reuse(data, monkeypatch):
    import json

    key = data.FIELDS[0]
    meta = {
        "chunks": [2, 2],
        "shape": [2, 3],
        "order": "C",
        "zarr_format": 2,
        "filters": None,
        "compressor": {"id": "blosc"},
        "dtype": "<f8",
    }
    x = np.arange(8, dtype="<f8").reshape(2, 4)
    request = {
        ".zmetadata": json.dumps(
            {"metadata": {key + "/.zarray": meta, key + "/.zattrs": {"units": "Wb"}}}
        ).encode()
    }
    for part, ix in data.chunks(key, meta):
        request[part] = Blosc().encode(x[:, ix[1].start : ix[1].start + 2].copy())
    monkeypatch.setattr(data, "read_remote", lambda sid, p: request.pop(p))
    sha = data.fetch(0, data.Limit())
    assert not request and data.fetch(0, data.Limit()) == sha
    d, a = data.load(0)
    np.testing.assert_array_equal(d[key], x[:, :3])
    assert a[key] == {"units": "Wb"}
    for k, spec in [
        ("unrelated", meta),
        (key, {**meta, "dtype": "O"}),
        (key, {**meta, "shape": [55000, 55000]}),
    ]:
        with pytest.raises(ValueError):
            data.validate(k, spec)
