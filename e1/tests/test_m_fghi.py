"""Verify four disjoint H1 lanes and independent two-rank reference slices."""

import hashlib
import json
from unittest.mock import patch

import numpy as np
import pytest
import torch

import m_fghi as m
import m_patch
from forecast import e5_probe, e5_run, fghi, model, training


def test_roster():
    panel = m.Panel()
    assert m.RUNS == fghi.RUNS == ("mf-f", "mf-g", "mf-h", "mf-i")
    assert tuple(panel.RUNS) == m.RUNS
    assert sum(panel.DEVICES.values(), ()) == tuple(range(8))
    assert tuple(panel.LOSSES.values()) == (
        "relative",
        "radial-mse",
        "mse+temperature-variance",
        "mse+ion-heat",
    )
    for name in m.RUNS:
        assert panel.schedule(name) == m_patch.schedule("m222")
        assert panel.RUNS[name] == (name, 3_200_000)
        assert len(panel.DEVICES[name]) == 2
        for rank in range(2):
            assert panel.rank_slice(name, rank) == slice(4 * rank, 4 * (rank + 1))
        with pytest.raises(ValueError):
            panel.rank_slice(name, 2)
    with pytest.raises(ValueError):
        panel.schedule("m222")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(17)
        original = m_patch.build("m222").state_dict()
        for name in m.RUNS:
            torch.manual_seed(17)
            net = panel.build(name)
            assert net.patch == (2, 2, 2) and net.tokens == (18, 12, 8)
            assert sum(p.numel() for p in net.parameters()) == panel.PARAMETERS[name] == 3_615_240
            assert all(torch.equal(v, original[k]) for k, v in net.state_dict().items())


def test_independent_fp32_reference(monkeypatch):
    visits = []

    class Host:
        def batch(self, ids, targets):
            visits.append((ids, targets))
            return ()

    mock = torch.nn.Identity()
    monkeypatch.setattr(e5_probe, "gradient", lambda *args: (torch.ones(1), torch.ones(3)))
    monkeypatch.setattr(e5_probe.dist, "reduce", lambda *args, **kwargs: None)
    draw = (list(range(8)), list(range(8, 16)))
    for rank in range(2):
        e5_probe.reference_pair(mock, Host(), draw, rank, 2)
    assert visits == [([0, 2, 4, 6], [8, 10, 12, 14]), ([1, 3, 5, 7], [9, 11, 13, 15])]
    for rank in range(2):
        ids, _ = e5_probe.partition(draw, 2, rank, 8)
        assert ids == draw[0][m.Panel().rank_slice("mf-g", rank)]


@pytest.mark.parametrize("run", m.RUNS)
def test_bind_once(run, tmp_path):
    sizes = [823] * 219 + [766]
    info = {
        "design": fghi._design(),
        "sizes": sizes,
        "initial_sha256": "a" * 64,
        "draw_sha256": hashlib.sha256(fghi._draws(sizes).tobytes()).hexdigest(),
        "dy": 0.01,
        "dz": 0.8,
        "radial_std": np.ones((9, 36)).tolist(),
        "density_rms": np.full((2, 36), 1e18).tolist(),
        "temperature_variance_mean": np.ones((2, 34)).tolist(),
        "ion_heat_rms": np.ones(34).tolist(),
        "mean_gradient_norms": {"mse": 1.0, "mf-h": 2.0, "mf-i": 4.0},
        "weights": {"mf-h": 0.05, "mf-i": 0.025},
    }
    raw = json.dumps(info).encode()
    (tmp_path / "fghi.json").write_bytes(raw)
    scales = {"markers": ["test"] * 220}
    for key, n in [("fields", 9), ("geometry", 11), ("controls", 3)]:
        scales[key] = {"mean": [0] * n, "std": [1] * n, "constant": [False] * n}
    (tmp_path / "cache").mkdir()
    (tmp_path / "cache/scales.json").write_text(json.dumps(scales))
    panel = m.Panel()
    with (
        patch.object(e5_run, "e5", e5_run.e5),
        patch.object(e5_probe, "e5", e5_probe.e5),
        patch.object(e5_run, "rollout_loss", model.rollout_loss),
        patch.object(e5_probe, "rollout_loss", model.rollout_loss),
        patch.object(training, "rollout_loss", model.rollout_loss),
    ):
        panel.bind(run, work=tmp_path)
        assert e5_run.e5 is e5_probe.e5 is panel
        assert e5_probe.rollout_loss is training.rollout_loss is e5_run.rollout_loss
        assert isinstance(e5_run.rollout_loss, fghi.Objective)
        assert e5_run.rollout_loss.run == run
        assert panel.FGHI_POLICY == m.policy(run, info, hashlib.sha256(raw).hexdigest())
        assert panel.FGHI_POLICY["loss"]["loss"] == panel.OBJECTIVE == m.LOSSES[run]
        assert panel.FGHI_POLICY["loss"]["coefficient"] == e5_run.rollout_loss.coefficient
        assert len(set(e5_run.artifacts(run))) == 958
        with pytest.raises(ValueError):
            panel.build(next(k for k in m.RUNS if k != run))
        with pytest.raises(ValueError):
            panel.bind(run, work=tmp_path)
