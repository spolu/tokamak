import base64
import gzip
import hashlib
import json
import tarfile
import time
from pathlib import Path
from unittest.mock import Mock

import pytest

from e0 import manifest
from e0 import upload as send


def test_frozen_roster():
    rows = manifest.runs()
    train = [
        r for r in rows if r["geometry_role"] == "fit" and 0 < r["geometry_first_train_size"] <= 32
    ]
    valid = [r for r in rows if r["geometry_role"] == "select"]
    expected = sorted(train + valid, key=lambda r: r["id"])
    assert send.PIN == manifest.PIN
    assert (len(train), len(valid), len(send.RUNS)) == (32, 16, 48)
    assert list(send.RUNS.items()) == [(r["id"], r["listed_bytes"]) for r in expected]
    assert set(manifest.PILOT) <= send.RUNS.keys()
    assert not any(r["id"] in send.RUNS for r in rows if r["geometry_role"] == "test")
    assert sum(send.RUNS.values()) == 14_705_134_269_440
    assert all(Path(r["archive"]).name == send.name(r["id"]) for r in expected)
    assert max(send.RUNS.values()) <= 1000 * send.PART
    names = [send.name(r["id"]) for r in expected]
    folder = Path(__file__).resolve().parents[1] / "results/E0"
    assert (folder / "archives.txt").read_text().splitlines() == names
    guide = (folder / "upload.md").read_text()
    assert "python3 upload.py " in guide
    assert not any(word in guide.lower() for word in ("train8", "train32", "validation", "pilot"))
    lines = guide.splitlines()
    assert [s for s in lines if s.startswith("gkeyll_tcv_miller_scan_")] == names


@pytest.mark.parametrize("sid", ["00192", "00044", "00255"])
def test_single_archive_by_path(tmp_path, monkeypatch, sid):
    staging = tmp_path / "source with spaces"
    staging.mkdir()
    path = synthetic(staging, sid)
    script = tmp_path / "bundle" / "upload.py"
    monkeypatch.setattr(send, "__file__", str(script))
    monkeypatch.chdir(tmp_path)
    ticket = Mock(return_value={"items": {sid: "chosen", "00193": "not chosen"}})
    monkeypatch.setattr(send, "ticket", ticket)
    transfer = Mock()
    monkeypatch.setattr(send, "upload", transfer)
    send.main([str(path.relative_to(tmp_path))])
    ticket.assert_called_once_with(script.with_name("upload.ticket.gz"))
    transfer.assert_called_once()
    src, key, size, item = transfer.call_args.args
    assert Path(src.name).resolve() == path and src.closed
    assert (key, size, item) == (path.name, send.RUNS[sid], "chosen")


def test_refuse_batch_and_unapproved_paths(tmp_path, monkeypatch):
    path = synthetic(tmp_path)
    link = tmp_path / send.name("00193")
    link.symlink_to(path)
    monkeypatch.setattr(send, "ticket", Mock(return_value={"items": {}}))
    network = Mock()
    monkeypatch.setattr(send, "request", network)
    for args in ([], [str(path), str(link)], ["--source", str(tmp_path)]):
        with pytest.raises(SystemExit) as exc:
            send.main(args)
        assert exc.value.code == 2
    for bad in (tmp_path, link, tmp_path / send.name("00196"), tmp_path / "00192.tar"):
        with pytest.raises(send.UploadError):
            send.main([str(bad)])
    send.ticket.assert_not_called()
    with pytest.raises(send.UploadError, match="not covered"):
        send.main([str(path)])
    network.assert_not_called()


def test_ticket_validation(tmp_path, monkeypatch):
    sid = "00192"
    monkeypatch.setattr(send, "PART", send.RUNS[sid])
    bucket = "gkeyll-train32-0123456789"
    url = "https://" + bucket + ".s3.fr-par.scw.cloud/" + send.name(sid)
    sign = "?X-Amz-Algorithm=AWS4-HMAC-SHA256&X-Amz-Signature=synthetic"
    item = {f: url + sign for f in ("head", "listing", "finish")}
    item.update(
        checksum=url + ".sha256" + sign,
        check_head=url + ".sha256" + sign,
        parts=[url + sign + "&uploadId=1&partNumber=1"],
    )
    doc = {
        "version": 1,
        "manifest": send.PIN,
        "part": send.PART,
        "bucket": bucket,
        "expires": int(time.time()) + 600,
        "items": {sid: item},
    }
    path = tmp_path / "test.ticket.gz"

    def save(obj):
        path.write_bytes(gzip.compress(json.dumps(obj).encode()))
        path.chmod(0o600)

    save(doc)
    assert send.ticket(path) == doc
    path.chmod(0o644)
    with pytest.raises(send.UploadError, match="chmod"):
        send.ticket(path)
    for bad in (
        {"expires": 0},
        {"manifest": "stale"},
        {"items": {"00008": item}},
        {"items": {sid: item | {"head": "https://other.invalid/" + sign}}},
        {"items": {sid: item | {"parts": [url + sign + "&uploadId=1&partNumber=2"]}}},
    ):
        save(doc | bad)
        with pytest.raises(send.UploadError):
            send.ticket(path)


def synthetic(tmp_path, sid="00192"):
    key = send.name(sid)
    h = tarfile.TarInfo(key[:-4])
    h.type = tarfile.DIRTYPE
    path = tmp_path / key
    path.write_bytes(h.tobuf() + b"x" * 512 + bytes(1024))
    return path


def test_confirmed_progress_and_heartbeat(monkeypatch, capsys):
    # A resumed prefix must not inflate speed, and a failed PUT must not advance it.
    clock = Mock(return_value=100.0)
    monkeypatch.setattr(send.time, "monotonic", clock)
    progress = send.Progress(send.name("00036"), send.RUNS["00036"], 149_528_000_000)
    assert "42.0%  149.5/355.6 GB  -- MB/s  ETA --" in progress.line()
    part = Mock(side_effect=[send.UploadError("bad checksum"), None, None])
    monkeypatch.setattr(send, "send_part", part)
    with pytest.raises(send.UploadError):
        progress.send("a", range(436_000_000), b"")
    assert progress.sent == 0
    progress.send("b", range(436_000_000), b"")
    progress.send("a", range(436_000_000), b"")
    clock.return_value = 110.0
    wait = Mock(side_effect=[False, True])
    monkeypatch.setattr(progress.stop, "wait", wait)
    progress.report()
    assert [call.args for call in wait.call_args_list] == [(10,), (10,)]
    line = capsys.readouterr().out.strip()
    assert line == "00036.tar  42.3%  150.4/355.6 GB  87.2 MB/s  ETA 39m14s"
    assert line in Path("results/E0/upload.md").read_text()
    assert send.duration(3599.8) == "1h00m00s"


def test_progress_cleanup_on_error(capsys):
    progress = send.Progress("example.tar", 100, 100)
    with pytest.raises(send.UploadError), progress:
        assert "verifying" in progress.line()
        raise send.UploadError("completion failed")
    assert not progress.thread.is_alive()
    assert "complete" not in capsys.readouterr().out


@pytest.mark.parametrize("blocks", [1, 2], ids=["htar", "tar"])
def test_resume_and_skip(tmp_path, monkeypatch, capsys, blocks):
    path = synthetic(tmp_path, "00036")
    header = path.read_bytes()[:512]
    member = tarfile.TarInfo(path.stem + "/example")
    member.size = 512
    data = header + member.tobuf() + b"x" * 512 + bytes(512 * blocks)
    path.write_bytes(data)
    item = {
        "head": "tar",
        "check_head": "sidecar",
        "checksum": "sha",
        "listing": "index",
        "finish": "final",
        "parts": [str(i + 1) for i in range(len(data) // 512)],
    }
    uploaded = {1: data[:512]}
    stored = {}
    puts = []

    def etag(b):
        return '"' + send.md5(b).hex() + '"'

    def request(method, url, body=None, headers=None, allow=()):
        if method == "HEAD":
            if url not in stored:
                assert 404 in allow
                return 404, {}, b""
            return 200, {"Content-Length": len(stored[url]), "ETag": etag(stored[url])}, b""
        if method == "GET":
            rows = "".join(
                f"<Part><PartNumber>{i}</PartNumber><Size>{len(b)}</Size><ETag>{etag(b)}</ETag></Part>"
                for i, b in uploaded.items()
            )
            return (
                200,
                {},
                f'<ListPartsResult xmlns="urn:bucket"><IsTruncated>false</IsTruncated>{rows}</ListPartsResult>'.encode(),
            )
        if method == "PUT":
            assert base64.b64decode(headers["Content-MD5"]) == send.md5(body)
            if url == "sha":
                assert headers["If-None-Match"] == "*"
                stored["sidecar"] = body
            else:
                puts.append(int(url))
                uploaded[int(url)] = body
            return 200, {"ETag": etag(body)}, b""
        assert method == "POST" and url == "final" and "sidecar" in stored
        assert body.index(b"<PartNumber>1") < body.index(b"<PartNumber>4")
        stored["tar"] = b"".join(uploaded[i] for i in sorted(uploaded))
        return 200, {}, b"<CompleteMultipartUploadResult/>"

    monkeypatch.setattr(send, "request", request)
    with path.open("rb") as f:
        send.upload(f, path.name, len(data), item, 2, 512)
        send.upload(f, path.name, len(data), item, 2, 512)
    output = capsys.readouterr().out
    assert f"00036.tar  {100 / len(item['parts']):.1f}%" in output
    assert output.count("100.0%") == 1 and output.count("complete  SHA256") == 1
    assert sorted(puts) == list(range(2, len(item["parts"]) + 1))
    assert stored["tar"] == path.read_bytes() == data
    assert stored["sidecar"] == f"{hashlib.sha256(data).hexdigest()}  {path.name}\n".encode()
    assert len(stored["sidecar"]) == send.digest_size(path.name)
    stored.clear()
    uploaded[1] = b"!" * 512
    with path.open("rb") as f, pytest.raises(send.UploadError, match="differs"):
        send.upload(f, path.name, len(data), item, 1, 512)
    assert not stored and len(puts) == len(item["parts"]) - 1


def test_bad_files(tmp_path):
    path = synthetic(tmp_path)
    with path.open("rb") as src:
        with pytest.raises(send.UploadError, match="expected"):
            send.inspect_file(src, path.name, 1)
        with pytest.raises(send.UploadError, match="tar root"):
            send.inspect_file(src, send.name("00221"), 2048)
    original = path.read_bytes()
    path.write_bytes(original[:-512])
    with path.open("rb") as src, pytest.raises(send.UploadError, match="expected"):
        send.inspect_file(src, path.name, len(original))
    for offset in (-512, -1):
        broken = bytearray(original)
        broken[offset] = 1
        path.write_bytes(broken)
        with path.open("rb") as src, pytest.raises(send.UploadError, match="terminator"):
            send.inspect_file(src, path.name, len(original))


def test_http_retries_no_secret_or_redirect(monkeypatch, capsys):
    con = Mock()
    monkeypatch.setattr(send.http.client, "HTTPSConnection", lambda *a, **kw: con)
    monkeypatch.setattr(send.time, "sleep", lambda s: None)

    def response(code):
        obj = Mock(status=code)
        obj.read.return_value = b"sensitive"
        return obj

    link = "https://example.invalid/sensitive?token=hidden"
    con.getresponse.side_effect = [
        OSError(link),
        response(503),
        response(200),
        response(307),
        response(403),
    ]
    assert send.request("PUT", link, b"sample")[0] == 200
    for _ in range(2):
        with pytest.raises(send.UploadError) as err:
            send.request("PUT", link, b"sample")
        assert "hidden" not in str(err.value)
    assert con.request.call_count == 5 and "hidden" not in capsys.readouterr().out
