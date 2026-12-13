"""Offline checks for M data migration, dedicated node identity and stage accounting."""

import io
import json
import tarfile
from pathlib import Path

import pytest


@pytest.fixture
def ctrl(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import scw_m

    monkeypatch.setattr(scw_m.cloud, "LOCAL", tmp_path)
    monkeypatch.setattr(scw_m, "LOCAL", tmp_path)
    monkeypatch.setattr(scw_m, "ROOT", tmp_path / "transfer")
    monkeypatch.setattr(scw_m, "RESERVE", tmp_path / "ledger.json")
    return scw_m


def put(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj))


def test_node_cannot_reuse_old_disk_or_alias(ctrl):
    for folder, label in (("", "original"), ("peer", "peer"), ("m1", "tokop-h100-m1")):
        path = ctrl.LOCAL / folder / "node.json"
        row = {
            "name": label,
            "alias": label,
            "server": label + "id",
            "group": "sg",
            "volume": label + "disk",
        }
        put(path, row)
    assert ctrl.identity(1) == row
    with pytest.raises(ValueError):
        ctrl.identity(5)
    for k, v in (
        ("volume", "originaldisk"),
        ("alias", "peer"),
        ("server", "peerid"),
        ("group", "other"),
    ):
        put(path, {**row, k: v})
        with pytest.raises(ValueError):
            ctrl.identity(1)


def test_validation_never_in_migration(ctrl, monkeypatch):
    stage = ctrl.stage
    monkeypatch.setattr(stage.m, "DATA", ctrl.LOCAL / "data")
    monkeypatch.setattr(stage.m, "PRIVATE", ctrl.LOCAL)
    manifest = {"train": [1, 2, 3], "val": [4]}
    put(stage.m.DATA / "manifest.json", manifest)
    for k, i in (("development", 1), ("audit", 2)):
        put(ctrl.LOCAL / f"sources-{k}.json", {"hashes": {str(i): str(i)}})
    seed = {
        "manifest_sha256": ctrl.digest(stage.m.DATA / "manifest.json"),
        "hashes": {"1": "1", "2": "2"},
        "sizes": {"1": 4, "2": 4},
    }
    assert stage.validate_seed(seed, manifest) == [3]
    for hashes in ({"1": "1", "4": "4"}, {"1": "1", "2": "changed"}, {"1": "1"}):
        altered = {**seed, "hashes": hashes, "sizes": dict.fromkeys(hashes, 4)}
        with pytest.raises(ValueError):
            stage.validate_seed(altered, manifest)


def test_private_transfer_hashes_checked_before_gate(ctrl, monkeypatch):
    stage = ctrl.stage
    monkeypatch.setattr(stage, "ROOT", ctrl.LOCAL)
    monkeypatch.setattr(stage.m, "CACHE", ctrl.LOCAL)
    (ctrl.LOCAL / "import.ready").touch()
    path = ctrl.LOCAL / "1.zip"
    path.write_bytes(b"good")
    seed = {"hashes": {"1": ctrl.digest(path)}, "sizes": {"1": 4}}
    stage.wait_for_import(seed)
    path.write_bytes(b"evil")
    with pytest.raises(ValueError, match="Bad imported"):
        stage.wait_for_import(seed)


def test_budget_held_across_restarts(ctrl):
    held = ctrl.reserve()
    assert held[0]["reserved"] == 7200
    with pytest.raises(RuntimeError, match="Unreconciled"):
        ctrl.reserve()
    held[0]["elapsed"] = 100
    put(ctrl.RESERVE, held)
    assert ctrl.reserve()[0]["elapsed"] == 100
    put(ctrl.RESERVE, [{"elapsed": ctrl.TOTAL - ctrl.LIMIT + 1}])
    with pytest.raises(RuntimeError, match="aggregate"):
        ctrl.reserve()


def test_no_credentials_or_zips_in_control_package(ctrl, monkeypatch):
    # Build an isolated allowlisted archive without depending on the private data.
    monkeypatch.chdir(ctrl.LOCAL)
    monkeypatch.setattr(ctrl, "ROOT", Path("transfer"))
    original = Path.is_file
    import scw_m

    def populate(self):
        if not original(self):
            self.parent.mkdir(exist_ok=True, parents=True)
            self.write_bytes(b"fixture")
        return original(self)

    monkeypatch.setattr(Path, "is_file", populate)
    Path(".env").write_text("do not send")
    Path("shot.zip").touch()
    with tarfile.open(fileobj=io.BytesIO(scw_m.package())) as archive:
        paths = archive.getnames()
        assert "scripts/m_acquire.py" in paths and "transfer/seed.json" in paths
        assert all(not p.startswith((".", "/")) or p == ".python-version" for p in paths)
        assert not any(p.endswith((".zip", ".npz", ".pt")) for p in paths)
