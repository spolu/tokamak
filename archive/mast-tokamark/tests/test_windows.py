import numpy as np
import pytest
import torch

from tokop.data.manufactured import STATS, fixture
from tokop.data.source import DATA, UPSTREAM
from tokop.data.windows import Windows, disjoint, features, uniform_indices
from tokop.metrics.scores import baseline, masked_loss, paired, score


def test_split_and_roundtrip(tmp_path):
    w = fixture(3)
    disjoint(w.shot_id[:2], w.shot_id[2:])
    with pytest.raises(ValueError):
        disjoint(w.shot_id[:2], w.shot_id[1:])
    np.testing.assert_array_equal(uniform_indices(21, 3), [0, 10, 20])
    w.save(tmp_path / "data.npz")
    other = Windows.load(tmp_path / "data.npz")
    assert other.target_y.shape == (3, 10, 120, 2)
    for key, value in vars(w).items():
        np.testing.assert_array_equal(value, getattr(other, key))


def test_no_label_or_realized_future_access():
    w = fixture(2)
    cmd = features(w, STATS, "command_only")
    replay = features(w, STATS, "benchmark_replay")
    w.target_y.fill(42.0)
    w.target_t = w.target_t + 50
    for a, b in zip(replay, features(w, STATS, "benchmark_replay"), strict=True):
        torch.testing.assert_close(a, b)
    w.actuator_x[w.actuator_t >= w.t0[:, None, None]] = 5e5
    for a, b in zip(cmd, features(w, STATS, "command_only"), strict=True):
        torch.testing.assert_close(a, b)
    assert not torch.equal(replay[2], features(w, STATS, "benchmark_replay")[2])
    assert not features(w, STATS, "benchmark_replay", True)[2].any()


def test_masked_denominator_and_mean_fallback():
    target = torch.tensor([[[[2.0, 3.0], [float("nan"), 1.0]]]])
    pred = torch.tensor([[[[1.0, 0.0], [1e9, 0.0]]]], requires_grad=True)
    loss = masked_loss(pred, target)
    assert loss == 3
    loss.backward()
    assert pred.grad[0, 0, 1, 0] == 0 and torch.isfinite(pred.grad).all()
    w = fixture(2)
    pred = baseline(w, STATS, "persistence")
    np.testing.assert_array_equal(pred[:, 0, 3, 0], np.repeat(500.0, 2))
    assert np.isfinite(score(w, pred, STATS)["nrmse"])


def test_bootstrap_whole_shots():
    assert paired({"a": 1, "b": 2}, {"a": 2, "b": 3})["ci95"] == [-1.0, -1.0]
    with pytest.raises(ValueError):
        paired({"a": 1}, {"b": 2})


@pytest.mark.skipif(
    not (UPSTREAM.exists() and (DATA / "manifest.json").exists()), reason="Run audit first"
)
def test_real_split_persistence_and_native_roundtrip():
    from tokop.data.tokamark import extract, membership, parity, prepared

    w, _, _ = prepared("val")
    splits, campaigns = membership()
    assert splits == membership()[0]
    assert set(w.shot_id) <= set(splits["val"])
    assert parity(w)["abs_difference"] < 1e-4
    first, _ = extract(splits["val"][:1], campaigns, 10)
    for key, values in vars(first).items():
        np.testing.assert_array_equal(values, getattr(w, key)[: len(first.shot_id)])
