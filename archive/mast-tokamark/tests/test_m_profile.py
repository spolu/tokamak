"""M-1 timing, restart integrity, aggregate reservations and pre-score comparisons."""

import io
import tarfile
from pathlib import Path

import numpy as np
import pytest
import torch

from tokop.cli.budget import Budget, atomic_json
from tokop.data.manufactured import STATS, fixture


@pytest.fixture
def modules(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import scw_m_profile as ctrl

    b = ctrl.budget
    monkeypatch.setattr(b, "BASE", tmp_path)
    monkeypatch.setattr(b, "ACQUISITION", tmp_path / "acq.json")
    monkeypatch.setattr(b, "LEDGER", tmp_path / "lease-ledger.json")
    atomic_json(b.ACQUISITION, [{"elapsed": 110, "reserved": 7200}])
    return ctrl


def test_exclusive_grid_and_total(modules):
    b = modules.budget
    lease = b.hold(1, "profile", 800)
    assert b.charged(b.ledger()) == 910
    with pytest.raises(RuntimeError, match="Unreconciled"):
        b.hold(2, "fit", 120, ["A-P-17"])
    assert 110 < b.settle(lease) < 120
    with pytest.raises(ValueError):
        b.settle(lease)
    with pytest.raises(ValueError):
        b.hold(5, "fit", 120, ["A-P-17"])
    with pytest.raises(ValueError):
        b.hold(1, "fit", 120, ["A-P-22"])
    b.hold(2, "fit", 18000, ["A-P-17"])
    with pytest.raises(RuntimeError, match="already assigned"):
        b.hold(3, "fit", 18000, ["A-P-17"])
    b.hold(3, "fit", 18000, ["A-P-18"])
    with pytest.raises(RuntimeError, match="Aggregate"):
        b.hold(1, "fit", 7100, ["D-P-19"])
    atomic_json(b.ACQUISITION, [{"elapsed": 1, "reserved": 7200}])
    with pytest.raises(ValueError, match="prior time"):
        b.ledger()


def test_prespecified_fallback(modules):
    b = modules.budget

    def choose(epoch):
        profiles = {
            k: {"epoch_estimate_s": epoch, "report_estimate_s": 60, "warmups": 5, "steps": 100}
            for k in modules.p.ARMS
        }
        return b.plan(profiles, 3600, 2400)

    assert set(choose(10)["estimates"]) == b.KEYS
    for epoch, want in [(22, 50), (40, 40), (150, 10)]:
        row = choose(epoch)
        assert row["attempts"][-1]["epochs"] == want
        assert set(row["estimates"]) == {k for k in b.KEYS if "-P-" in k}
    assert not choose(400)["estimates"]


def test_timing_projection(modules):
    p = modules.p
    result = p.estimates([0.03] * 100, 1.0, {"write_s": 0.2, "read_s": 0.3}, 0.1, 56410)
    assert result["epoch_estimate_s"] == pytest.approx(1.15 * (221 * 0.03 + 2.1))
    with pytest.raises(ValueError):
        p.estimates([0.03] * 99, 1.0, {}, 0.1, 56410)
    with tarfile.open(fileobj=io.BytesIO(modules.bundle(p.FILES))) as archive:
        assert set(archive.getnames()) == set(p.software())
        assert not any(name.startswith(("artifacts/runs/", ".cache/")) for name in archive.getnames())


def test_disposable_reload_and_matching(modules, tmp_path):
    p = modules.p
    w = fixture(4)
    w.actuator_t = w.actuator_t.copy()
    h = np.repeat(w.profile_x[:, None], 10, axis=1)
    mc = {"sensor_mean": np.zeros(115), "sensor_std": np.ones(115), "sensor_use": np.ones(115, bool)}
    inputs = p.b.prepare(w, h, np.ones((4, 10, 115)), STATS, mc, "cpu")
    index, mask = p.epoch_inputs(4, 17, 1, "cpu")
    budget = Budget(tmp_path / "budget.json")
    model, opt = p.initialize("C-P", 17, "cpu")
    with pytest.raises(ValueError, match="uninitialized"):
        p.checkpoint_io(tmp_path / "probe.pt", model, opt, "C-P", inputs)
    out = model(*inputs)
    sum(y.square().mean() for y in out).backward()
    opt.step()
    io = p.checkpoint_io(tmp_path / "probe.pt", model, opt, "C-P", inputs)
    assert io["bytes"] > 1e6 and io["reloaded"]
    assert not (tmp_path / "probe.pt").exists()
    pred = p.predict(model, inputs, STATS, 4, budget)
    assert pred.shape == w.target_y.shape and np.isfinite(pred).all()
    order, again = p.epoch_inputs(4, 17, 1, "cpu")
    torch.testing.assert_close(index, order)
    torch.testing.assert_close(mask, again)
    with pytest.raises(ValueError):
        p.epoch_inputs(4, 17, 0, "cpu")
    with pytest.raises(ValueError):
        p.initialize("E-P", 17, "cpu")
