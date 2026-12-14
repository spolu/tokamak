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


def test_handoff_requires_verified_files_and_complete_ledger(peer, tmp_path, monkeypatch):
    import relay_peer as relay

    keys = relay.expected(
        {
            "plan": {
                "stages": {"past": ["pastlocal", "pastfno12", "pastwide24"]},
                "seeds": list(range(17, 27)),
            }
        }
    )
    assert len(set(keys)) == 30
    ledger = {"setup": 25, **dict.fromkeys(keys, 320)}
    relay.check_ledger(ledger, keys)
    with pytest.raises(ValueError, match="stage ledger"):
        relay.check_ledger(ledger, keys[:-1])
    with pytest.raises(ValueError, match="fit accounting"):
        relay.check_ledger({**ledger, keys[0]: 7201}, keys)
    monkeypatch.setattr(relay, "ROOT", tmp_path)
    monkeypatch.setattr(relay, "PEER", tmp_path / "peer")
    (tmp_path / "campaign").mkdir()
    src = relay.PEER / "campaign" / keys[0]
    src.mkdir(parents=True)
    for n in relay.FILES:
        (src / n).write_bytes(n.encode())
    (src / "scores.json").write_text(
        json.dumps(
            {
                "prediction_sha256": relay.sha(src / "pred.npy"),
                "checkpoint_sha256": relay.sha(src / "best.pt"),
            }
        )
    )
    events = []
    monkeypatch.setattr(relay, "transfer", lambda *a: events.append("copied"))
    monkeypatch.setattr(relay, "command", lambda *a: events.append("verified"))
    relay.install(None, keys[0])
    assert events == ["copied", "verified"]
    dst = relay.ROOT / "campaign" / keys[0]
    assert relay.check_fit(dst) == relay.check_fit(src)
    (src / "best.pt").write_bytes(b"bad")
    with pytest.raises(ValueError, match="changed fit"):
        relay.install(None, keys[0])
    assert len(events) == 2


def test_peer_scoring_cannot_substitute_another_campaign(peer, tmp_path):
    import followup_scores as fs

    (tmp_path / "campaign.json").write_text("{}")
    with pytest.raises(ValueError, match="Peer must match"):
        fs.verify_inputs("A", tmp_path)
    with pytest.MonkeyPatch.context() as mp:
        other = tmp_path / "original"
        other.mkdir()
        (other / "campaign.json").write_text('{"different":true}')
        mp.setattr(fs, "NEW", other)
        with pytest.raises(ValueError, match="Peer must match"):
            fs.verify_inputs("past", tmp_path)
