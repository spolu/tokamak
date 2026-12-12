import json
import os

import pytest
import torch

from tokop.cli import scale


def _probe_job(root, selection, config, seed, name):
    # Top-level so spawn can import it. Exclusive creation catches duplicate dispatches.
    with (root / f"{name}-{seed}").open("x") as out:
        json.dump([os.getpid(), torch.get_num_threads(), torch.get_num_interop_threads()], out)


def test_parallel_dispatch_isolated_and_in_seed_order(tmp_path, monkeypatch):
    monkeypatch.setattr(scale, "fit_job", _probe_job)
    for expected, seed in zip(scale.SEEDS, scale.trained_seeds(tmp_path, {}, {}, jobs=2), strict=True):
        assert seed == expected
        for name in scale.MODELS:
            pid, threads, interop = json.loads((tmp_path / f"{name}-{seed}").read_text())
            assert pid != os.getpid()
            assert threads == torch.get_num_threads()
            assert interop == 1
    assert len(list(tmp_path.iterdir())) == len(scale.SEEDS) * len(scale.MODELS)


def test_ablation_dispatch_does_not_retrain_references(tmp_path, monkeypatch):
    monkeypatch.setattr(scale, "fit_job", _probe_job)
    assert tuple(scale.trained_seeds(tmp_path, {}, {}, 1, scale.ABLATIONS)) == scale.SEEDS
    assert {f.name for f in tmp_path.iterdir()} == {
        f"{name}-{seed}" for name in scale.ABLATIONS for seed in scale.SEEDS
    }
    assert not set(scale.ABLATIONS).intersection(scale.MODELS)


def test_fit_rejects_changed_audit_and_reuses_completed_job(tmp_path, monkeypatch):
    selection = {"val_sha256": "original"}
    monkeypatch.setattr(scale, "training_data", lambda root: (None, None, {}, selection))
    calls = []
    monkeypatch.setattr(scale, "fit", lambda *a, **kw: calls.append(kw["seed"]))
    for _ in range(2):
        scale.fit_job(tmp_path, selection, {}, 17, "local")
    assert calls == [17]
    with pytest.raises(ValueError, match="Worker data differs"):
        scale.fit_job(tmp_path, {"val_sha256": "different"}, {}, 17, "local")
    with pytest.raises(ValueError, match="Different experiment"):
        scale.fit_job(tmp_path, selection, {"epochs": 5}, 17, "local")
