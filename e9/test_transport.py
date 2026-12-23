"""Synthetic checks. No cloud, private records, fitting runs or checkpoint required."""

import numpy as np
import pytest
import torch

from e0.physics import EV
from e10.test_xl import fixture

from . import views
from .dataset import CENTER, LABELS, ORIGINS, ROSTER, TRAIN, guard, targets, train_span
from .delay import OFFSETS, curve, detrend
from .faft import flux, measured, pattern, project, rotations
from .local import NAMES, physical, recover
from .probe import BATCH, SEEDS, STEPS, Probe, batches, ridge
from .score import contrast, metric


def test_boundaries_and_joint_covariance():
    assert list(ORIGINS[::25]) == [49, 74, 99, 124, 149, 174]
    assert ORIGINS[-1] + 25 == 199 and ORIGINS[0] - 49 == 0
    # No y variation. Time centering separately per snapshot would produce zero.
    a = np.broadcast_to(np.arange(8, dtype=float)[:, None], (8, 3))
    w = np.array([0.25, 0.5, 0.25])
    g = targets(1e20 * a, -a, 3e20 * a, a, w, [1, 5], 3)
    np.testing.assert_allclose(g, [[-2 / 3, 6, 3e17 * EV], [-2 / 3, 18, 3e17 * EV]])
    for i in (-1, 6):
        with pytest.raises(ValueError, match="support"):
            targets(a, a, a, a, w, [i], 3)


def test_orthogonal_span_uses_only_training_rows():
    a = np.random.default_rng(42).normal(size=(30, 50))
    z, _ = train_span(a, 12)
    np.testing.assert_allclose(z @ z[:12].T, a @ a[:12].T, atol=1e-10)
    a[12:] *= 30
    altered, _ = train_span(a, 12)
    np.testing.assert_allclose(z[:12], altered[:12], atol=1e-10)


@pytest.fixture
def artificial(monkeypatch):
    # Use a few origins to keep the temporal and leakage checks small.
    t = ORIGINS[::25]
    monkeypatch.setattr(views, "ORIGINS", t)
    monkeypatch.setattr(views, "TIMES", t[:, None] + np.arange(-3, 1))
    rng = np.random.default_rng(172)
    n = len(ROSTER)
    return {
        "rings": rng.normal(size=(n, 200, 34, len(LABELS))),
        "shear": rng.normal(size=(n, 200, 4)),
        "target": rng.normal(size=(n, len(t), 3, 3)),
        "past": rng.normal(size=(n, len(t), 4, 3)),
        "full": rng.normal(size=(n, 175, views.WIDTH)).astype("f4"),
    }


def test_validation_cannot_change_training_or_earlier_predictions(artificial):
    later = {k: v.copy() for k, v in artificial.items()}
    for k in ("full", "rings", "shear"):
        later[k][TRAIN:, views.ORIGINS[1] + 1 :] += 1e4
    later["target"][TRAIN:] += 1e5
    later["past"][TRAIN:, 2:] -= 1e5
    for view in views.VIEWS:
        a, b = [views.inputs(d, view) for d in (artificial, later)]
        assert a.shape == (24, 6, 4, 1402)
        np.testing.assert_array_equal(a[:TRAIN], b[:TRAIN])
        np.testing.assert_array_equal(a[TRAIN:, :2], b[TRAIN:, :2])
        assert np.any(a[TRAIN:, 2:] != b[TRAIN:, 2:])
        if view in ("A", "B", "D", "E", "F0"):
            assert not a[:, :, :-1, : views.WIDTH].any()
    for (name, f, rule), (alt, g, ref) in zip(
        views.simple(artificial), views.simple(later), strict=True
    ):
        assert name == alt and rule == ref
        np.testing.assert_array_equal(f[:, :2], g[:, :2])
        if name == "flux":
            x = artificial["rings"][:, :, CENTER, -1][:, views.ORIGINS]
            np.testing.assert_allclose(f, x[..., None] * rule["slope"] + rule["intercept"])


def test_stale_and_nested_measurements(artificial):
    a = views.inputs(artificial, "Both")
    b = views.inputs(artificial, "Stale")
    changed = np.flatnonzero((a != b).any((0, 1, 2)))
    cells = set((changed - views.RINGS) // len(LABELS) + 1)
    assert cells == set(range(2, 7)) | set(range(18, 23))
    assert len(changed) == 10 * len(LABELS)
    raw = artificial["rings"][:, :, 1, 0][:, views.TIMES - 40]
    x = b[..., views.RINGS + len(LABELS)]
    np.testing.assert_allclose(
        x / x[:TRAIN].std(), (raw - raw[:TRAIN].mean()) / raw[:TRAIN].std(), atol=1e-6
    )
    r = views.inputs(artificial, "R")
    assert not r[:, :, :-1, views.TRAIL : views.INNER].any()
    assert not r[..., views.WIDTH + 1].any()
    with pytest.raises(ValueError):
        views.inputs(artificial, "Unknown")


def test_local_rule_reproduces_padded_ridge(artificial):
    a = views.inputs(artificial, "D")
    x = physical(artificial["rings"], 0.12 / 36)[:, views.ORIGINS]
    y = artificial["target"][:TRAIN, ..., 0].reshape(-1, 3)
    expected = ridge(a.reshape(-1, 4, 1402), y)
    mu, s, b, beta = recover(x[:TRAIN].reshape(-1, len(NAMES)), y)
    np.testing.assert_allclose((b + (x - mu) / s @ beta).reshape(-1, 3), expected, atol=1e-6)
    # Same ridge definition in the wide (dual) path.
    rng = np.random.default_rng(4)
    z = rng.normal(size=(10, 21))
    z -= z[:5].mean(0)
    z /= np.sqrt(np.mean(np.sum(z[:5] ** 2, axis=1)))
    truth = y[:5]
    coef = np.linalg.solve(z[:5].T @ z[:5] + 0.25 * np.eye(21), z[:5].T @ (truth - truth.mean(0)))
    np.testing.assert_allclose(ridge(z, truth), truth.mean(0) + z @ coef, atol=1e-12)


def test_probe_draws_and_causal_attention():
    assert STEPS == 512 and BATCH == 4
    for seed in SEEDS:
        i = batches(seed)
        assert i.shape == (STEPS, BATCH) and i.min() >= 0 and i.max() < TRAIN * len(ORIGINS)
        np.testing.assert_array_equal(i, batches(seed))
    net = Probe()
    assert sum(p.numel() for p in net.parameters()) == 62345
    a = torch.randn(4, 4, 1402)
    b = a.clone()
    b[:, -1] += 1
    assert net(a).shape == (4, 9)
    torch.testing.assert_close(net.net(a)[:, :3], net.net(b)[:, :3])


def test_time_reversal_uses_no_wrap():
    rng = np.random.default_rng(171)
    g = rng.normal(size=(8, 200))
    outer = np.zeros_like(g)
    outer[:, 7:] = g[:, :-7]
    for anchor in (False, True):
        r = curve(outer[..., None], g, anchor_flux=anchor)[:, :, 0]
        np.testing.assert_array_equal(OFFSETS[r.argmax(0)], np.full(8, 7))
        np.testing.assert_allclose(r[OFFSETS == 7], 1)
    np.testing.assert_allclose(detrend(g + 4 * np.arange(200)), detrend(g), atol=1e-12)


def test_losses_not_ensemble_and_reversals():
    y = np.tile([-1.0, 2.0, 3.0, 1.0], (16, 1))
    estimates = np.stack([y + 1, y - 1])
    m = metric(y, estimates, 0.0, 2.5, np.ones_like(y))
    assert m["rmse"] == 1 and m["within"] == 1 and m["bursts"] == 16
    assert m["reversals"] == 16 and m["recall"] == 0.5 and m["reversal_sign"] == 0.5
    d = contrast(y, estimates, y[None])
    assert d["all"] == 1 and d["nonoverlap"] == 1 and d["wins"] == 16


def test_ion_flux_adjoint_and_phase_controls():
    one, geo, scale = fixture()
    y = np.stack([one, one * 0.9, one * 1.05])
    y[:, 0] = y[:, 0] * 3
    z = torch.tensor(y / scale.std[:, None, None, None], requires_grad=True)
    obs = flux(z, scale, geo)
    assert obs.item() == pytest.approx(measured(y, geo), rel=1e-11)
    grad = torch.autograd.grad(obs, z)[0]
    assert grad[:, 1].count_nonzero() and not grad[:, 0].count_nonzero()
    a = pattern(z.detach().numpy())
    controls = np.stack(list(rotations(a[:, 8], np.random.default_rng(10))))
    np.testing.assert_allclose(controls[0].std(-2), a[:, 8].std(-2), atol=1e-12)
    result = project(grad.numpy(), a, controls)
    edit = torch.zeros_like(z)
    edit[-1, 8, 12] = 1e-6 * torch.tensor(a[-1, 8, 12])
    fd = (flux(z + edit, scale, geo) - flux(z - edit, scale, geo)) / 2e-6
    assert fd.item() == pytest.approx(result["phi"][-1, 12], rel=1e-6)


def test_hold(tmp_path):
    (tmp_path / "HOLD").touch()
    with pytest.raises(RuntimeError, match="Hold"):
        guard(tmp_path / "data", tmp_path / "models")
