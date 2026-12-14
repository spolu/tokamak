from pathlib import Path

import pytest
import torch

from tokop.cli.budget import atomic_json
from tokop.data.source import digest


@pytest.fixture
def screen(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import cd_screen

    return cd_screen


def spec(screen):
    cp = screen.cp
    keys = cp.partition()
    fits = {k: 4000 for k in cp.GRID}
    plan = {
        "epochs": 26,
        "shards": keys,
        "fits": fits,
        "seconds": {n: 61800 for n in keys},
        "per_stage_overhead": 1200,
    }
    return {"plan": plan, "profiles": {name: {"microbatch": 256} for name in cp.cd.ARMS}}


def test_only_shrink(screen):
    original = spec(screen)["plan"]
    small = screen.restrict(original)
    assert sum(small["seconds"].values()) == sum(small["stage_seconds"].values()) == 151200
    assert len(small["fits"]) == 36
    for node, keys in small["shards"].items():
        assert keys == [k for k in original["shards"][node] if int(k[-2:]) in (17, 18, 19)]
        assert len(keys) == 9 and keys[0] == original["shards"][node][0]
    with pytest.raises(ValueError):
        screen.restrict({**original, "epochs": 30})
    original["shards"]["1"].pop(0)
    with pytest.raises(ValueError):
        screen.restrict(original)


def test_validate_transition_and_reject_tampering(screen, tmp_path):
    parent = spec(screen)
    reduced = {**parent, "plan": screen.restrict(parent["plan"])}
    key = "C2.0-17"
    folder = tmp_path / key
    folder.mkdir()
    curve = [
        {
            "epoch": 1,
            "updates": 221,
            "train_seconds": 108,
            "selection_seconds": 1,
            "selection_nrmse": 0.44,
        }
    ]
    atomic_json(folder / "curve.json", curve)
    atomic_json(tmp_path / "budget.json", {"setup": 33, key: 112})
    atomic_json(tmp_path / "campaign.json", {"original": True})
    state = {
        "meta": screen.cp.metadata(parent, key, screen.SHA),
        "curve": curve,
        "best_epoch": 1,
        "optimizer": {"state": {1: {"step": torch.tensor(221)}}},
    }
    torch.save(state, folder / "latest.pt")
    cut = {
        "key": key,
        "epochs": 1,
        "sha256": {p.name: digest(p) for p in tmp_path.glob("**/*") if p.is_file()},
    }
    screen.resume(tmp_path, 1, reduced, cut)
    state["optimizer"]["state"][1]["step"] = torch.tensor(220)
    torch.save(state, folder / "latest.pt")
    with pytest.raises(ValueError, match="Changed transition"):
        screen.resume(tmp_path, 1, reduced, cut)
    cut["sha256"]["latest.pt"] = digest(folder / "latest.pt")
    with pytest.raises(ValueError, match="optimizer"):
        screen.resume(tmp_path, 1, reduced, cut)
