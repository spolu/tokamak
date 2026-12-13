"""No cloud, keys or payments: synthetic fingerprint, staged identity and transfer checks."""

import base64
import hashlib
import io
import json
import tarfile
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture
def peer(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import scw_peer as p

    monkeypatch.setattr(p.cloud, "LOCAL", tmp_path)
    monkeypatch.setattr(p, "LOCAL", tmp_path / "peer")
    p.LOCAL.mkdir()
    return p


def test_new_host_requires_provider_fingerprint(peer, monkeypatch):
    c = peer.cloud
    node = {"server": "s", "alias": "peer"}
    s = {"public_ips": [{"address": "192.0.2.1", "tags": [c.TAG]}]}
    blob = b"test-public-key"
    fp = "SHA256:" + base64.b64encode(hashlib.sha256(blob).digest()).decode().rstrip("=")
    key = base64.b64encode(blob).decode()
    line = f"192.0.2.1 ssh-ed25519 {key}"
    scan = SimpleNamespace(stdout=f"# banner\n{line}\n", returncode=0)
    monkeypatch.setattr(c, "subprocess", SimpleNamespace(run=lambda *a, **kw: scan))
    values = []
    monkeypatch.setattr(c, "scw", lambda *a: values)
    assert not c.pin_host(node, s)
    values.append({"key": "ssh-host-fingerprints", "value": "256 SHA256:bad root (ED25519)"})
    with pytest.raises(RuntimeError, match="fingerprint"):
        c.pin_host(node, s)
    assert not (c.LOCAL / "known_hosts").exists()
    values[0]["value"] = f"256 {fp} root (ED25519)"
    assert c.pin_host(node, s)
    assert (c.LOCAL / "known_hosts").read_text() == f"peer ssh-ed25519 {key}\n"
    with pytest.raises(FileExistsError):
        c.pin_host(node, s)


def test_refuse_primary_server_or_disk(peer):
    base = {"server": "a", "alias": "a", "volume": "disk", "group": "group"}
    alt = {"server": "b", "alias": "b", "volume": "other", "group": "group", "name": "tokop-h100-past"}
    (peer.cloud.LOCAL / "node.json").write_text(json.dumps(base))
    path = peer.LOCAL / "node.json"
    path.write_text(json.dumps(alt))
    assert peer.peer() == alt
    for bad in [
        {"server": "a"},
        {"volume": "disk"},
        {"group": "default"},
        {"alias": "a"},
        {"name": "tokop-h100"},
    ]:
        path.write_text(json.dumps({**alt, **bad}))
        with pytest.raises(ValueError):
            peer.peer()


def test_peer_software_bundle_excludes_data_and_credentials(peer):
    with tarfile.open(fileobj=io.BytesIO(peer.package())) as archive:
        files = archive.getnames()
    assert {"scripts/followup_peer.py", "scripts/probe_capacity.py", "uv.lock"} <= set(files)
    assert not any(n.endswith((".npz", ".pt", ".npy")) or ".cache" in n for n in files)
