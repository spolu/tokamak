"""Offline checks for the matched actuator/history input contracts."""

from pathlib import Path

import numpy as np
import pytest
import torch

from tokop.data.manufactured import STATS, fixture
from tokop.data.windows import features
from tokop.models.operator import Operator


@pytest.fixture(autouse=True)
def scripts(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))


def test_history_alignment_padding_and_coverage():
    from history_data import coverage, history

    t = 0.005 * np.arange(20)
    x = np.arange(len(t) * 120 * 2, dtype=float).reshape(len(t), 120, 2)
    x[8] = np.nan
    h, end = history(t, x, t[[0, 8, 15]])
    np.testing.assert_array_equal(end, [0, 8, 15])
    assert np.isnan(h[0, :9]).all()
    np.testing.assert_array_equal(h[-1], x[6:16])
    assert coverage(h, end)["10"]["no_origin_but_history"] == 1
    assert coverage(h, end)["10"]["all_frames_both_signals"] == 0
    assert coverage(h, end)["6"]["all_frames_both_signals"] == 1
    with pytest.raises(ValueError, match="off-grid"):
        history(t, x, np.array([t[0] + 0.001]))


def test_control_subsets_and_cut_equality():
    from information import arms, audit_controls, invariant

    plan, configs = arms("actuator")
    assert len(configs) == 9 and plan["seeds"] == list(range(17, 22))
    w = fixture(2)
    w.actuator_x[:, 20, :] = [1, 2, 3e4, 4]
    w.actuator_x[0, 21, 2] = np.nan
    counts = audit_controls(w, STATS)
    assert counts == {"past": 0, "targets": 800, "beam": 399, "nobeam": 1200, "replay": 1599}
    for arm, allowed in [("beamlocal", [2]), ("targetsfno12", [0, 1]), ("nobeamwide24", [0, 1, 3])]:
        a = invariant(w, STATS, configs[arm])[2]
        assert torch.all(a[:, 19, 4:] == 1)
        assert torch.where(a[0, 20, 4:])[0].tolist() == allowed
        for j in range(4):
            assert bool(a[0, 20, j]) == (j in allowed)


@pytest.mark.parametrize("kind", ["local", "dilated", "fno12"])
def test_temporal_context_is_trainable_and_only_sees_admitted_lags(kind):
    from information import arms, build, invariant

    w = fixture(2)
    h = np.repeat(w.profile_x[:, None], 10, axis=1)
    h[0, 2] = np.nan
    _, configs = arms("memory")
    assert len(configs) == 12
    cfg = configs["h3" + kind]
    torch.manual_seed(17)
    model = build(cfg)
    torch.manual_seed(17)
    original = Operator(cfg["kind"], **cfg["architecture"])
    batch = invariant(w, STATS, cfg, h, model=model)
    assert batch[1].shape == (2, 120, 38)
    assert not batch[1][:, :, 2:30].count_nonzero()
    assert batch[1][:, :, 30:].count_nonzero()
    assert (
        sum(p.numel() for p in model.parameters()) - sum(p.numel() for p in original.parameters())
        == 36 * 32
    )
    y = model(*batch)
    torch.testing.assert_close(y, original(*features(w, STATS, "command_only")), rtol=1e-4, atol=2e-6)
    y.square().mean().backward()
    grad = model.step.lift.weight.grad
    assert torch.isfinite(grad).all() and not grad[:, 4:32].count_nonzero()
    assert grad[:, 32:40].count_nonzero()
    with torch.no_grad():
        model.step.lift.weight[:, 32:40].fill_(0.01)
        assert not torch.equal(y, model(*batch))
    invariant(w, STATS, cfg, h, model=model)
    with pytest.raises(ValueError, match="Wrong temporal"):
        invariant(w, STATS, {**cfg, "future": "beam"}, h)
