import hashlib
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from e0 import stage as st
from e0.manifest import admission

URL = "https://example.s3.fr-par.scw.cloud/gkeyll_tcv_miller_scan_00222.tar"
TAG = '"' + "a" * 32 + '"'


def sha(data):
    return hashlib.sha256(data).hexdigest()


@pytest.mark.parametrize("cut", [0, 117, 512, 973])
def test_local_prefix_is_read_only(tmp_path, monkeypatch, cut):
    data = bytes(range(256)) * 4 + bytes(512)
    row = admission("00222") | {"listed_bytes": len(data)}
    monkeypatch.setattr(st, "admission", lambda sid: row)
    monkeypatch.setattr(st.shutil, "disk_usage", lambda _: SimpleNamespace(free=10**11))
    monkeypatch.setattr(st, "CHUNK", 117)
    monkeypatch.setattr(st, "fetch_range", lambda url, tag, a, b, n: data[a:b])
    p = tmp_path / "00222.part"
    p.write_bytes(data[:cut])
    args = {"prefix": p if cut else None, "saved": cut, "prefix_sha256": sha(data[:cut])}
    if cut:
        with pytest.raises(ValueError, match="source differ"):
            st.stage(tmp_path, row, URL, TAG, sha(data), **(args | {"prefix_sha256": "0" * 64}))
        assert not (tmp_path / "00222.json").exists()
        (tmp_path / "00222.suffix").unlink()
    receipt = st.stage(tmp_path, row, URL, TAG, sha(data), **args)
    assert receipt["sha256"] == sha(data) and receipt["prefix_bytes"] == cut
    assert p.read_bytes() == data[:cut]
    assert (tmp_path / ("00222.suffix" if cut else "00222.tar")).read_bytes() == data[cut:]
    with pytest.raises(FileExistsError):
        st.stage(tmp_path, row, URL, TAG, sha(data), **args)


def test_validation_requires_its_own_scope_and_review(tmp_path):
    row = admission("00044", pilot=False)
    for kwargs in ({}, {"validation": True}):
        with pytest.raises(ValueError):
            st.stage(tmp_path, row, URL, TAG, "a" * 64, **kwargs)
    assert not list(tmp_path.iterdir())


def test_pinned_ranges(monkeypatch):
    client = Mock()
    monkeypatch.setattr(st.LOCAL, "client", client, raising=False)
    r = Mock(status_code=206, content=b"ok")
    r.headers = {"ETag": TAG, "Content-Range": "bytes 5-6/7", "Content-Length": "2"}
    from contextlib import nullcontext

    client.get.return_value = nullcontext(r)
    assert st.fetch_range(URL, TAG, 5, 7, 7) == b"ok"
    assert client.get.call_args.kwargs["headers"]["If-Match"] == TAG
    r.headers["ETag"] = '"changed"'
    with pytest.raises(ValueError, match="range"):
        st.fetch_range(URL, TAG, 5, 7, 7)
    r.status_code = 200
    with pytest.raises(ValueError, match="HTTP 200"):
        st.fetch_range(URL, TAG, 5, 7, 7)
