"""Offline accounting, scheduling, transfer scope, and worker fingerprints."""

import io
import tarfile
from pathlib import Path

import pytest

from tokop.cli.budget import atomic_json


@pytest.fixture
def controller(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import scw_m_train as ctl

    b = ctl.budget
    monkeypatch.setattr(b, "BASE", tmp_path)
    monkeypatch.setattr(b, "ACQUISITION", tmp_path / "acq.json")
    monkeypatch.setattr(b, "LEDGER", tmp_path / "leases.json")
    atomic_json(b.ACQUISITION, [{"elapsed": 3500, "reserved": 7200}])
    return ctl


def observed(c):
    return c.p.b.read(c.p.PUBLIC / "M-1-admission.json")["timings"]


@pytest.mark.parametrize("nodes", [1, 2, 3, 4])
def test_sealed_plan(controller, nodes):
    c = controller
    b = c.budget
    leases = [b.hold(i, "prepare", 900) for i in range(1, nodes + 1)]
    profile = observed(c)
    plan = c.shard.assignment(profile, 3500, nodes, 900)
    assert plan["review"]["attempts"][-1]["epochs"] == 30
    flat = [k for keys in plan["shards"] for k in keys]
    assert set(flat) == {k for k in b.KEYS if "-P-" in k} and len(flat) == 20
    assert b.activate(leases, plan) == 3500 + sum(plan["seconds"])
    assert b.charged(b.ledger()) <= 43200
    for lease in leases:
        assert c.live(lease)["phase"] == "fit"
        b.settle(lease)
    assert b.charged(b.ledger()) < 3510
    with pytest.raises(RuntimeError, match="already assigned"):
        b.hold(1, "fit", 120, [flat[0]])


def test_refuse_underfunded_or_duplicate(controller):
    c = controller
    b = c.budget
    leases = [b.hold(i, "prepare", 900) for i in [1, 2]]
    profile = observed(c)
    plan = c.shard.assignment(profile, 3500, 2, 900)
    plan["seconds"][0] -= 1
    with pytest.raises(ValueError, match="underfunded"):
        b.activate(leases, plan)
    plan["seconds"][0] += 1
    plan["shards"][1][0] = plan["shards"][0][0]
    with pytest.raises(ValueError, match="Duplicate"):
        b.activate(leases, plan)
    assert b.charged(b.ledger()) == 5300


def test_private_transfer_only(controller):
    transfer = controller.transfer
    key = "ssh-ed25519 " + "a" * 68
    line = transfer.rule("10.72.13.4", key + " transfer")
    assert line.startswith(
        'restrict,from="10.72.13.4",command="cd /srv/tokop/m && exec /usr/bin/tar -cf - '
    )
    assert line.endswith(key) and "train/train.npz" in line
    assert all(
        str(f).startswith("artifacts/runs/") and f.suffix in (".npz", ".json")
        for f in transfer.data_files()
    )
    assert len(set(transfer.data_files())) == 18
    assert len(line) < 4096
    with pytest.raises(ValueError):
        transfer.rule("203.0.113.1", key)
    with pytest.raises(ValueError):
        transfer.rule("10.72.13.4", key + "\n" + key)


def test_bundle_generated_relative_to_campaign(controller, tmp_path, monkeypatch):
    c = controller
    monkeypatch.setattr(c.p, "CERT", Path("evidence"))
    monkeypatch.setattr(c.p, "ROOT", Path("profile"))
    monkeypatch.setattr(c.p, "FILES", [])
    monkeypatch.setattr(c.shard, "FILES", [])
    monkeypatch.chdir(tmp_path)
    for k in c.transfer.profile.CERTS:
        atomic_json(c.p.CERT / f"{k}.json", {})
    for k in ("campaign", "profile"):
        atomic_json(c.p.ROOT / f"{k}.json", {})
    for k in ("pyproject.toml", ".python-version"):
        Path(k).touch()
    data, _ = c.transfer.bootstrap()
    with tarfile.open(fileobj=io.BytesIO(data)) as archive:
        assert set(archive.getnames()) == {
            str(f) for f in Path(".").rglob("*") if f.is_file() and f.name not in ("acq.json",)
        }
