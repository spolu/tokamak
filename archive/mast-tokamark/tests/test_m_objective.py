"""Check M reconstruction losses, deterministic sampling, and exact microbatch weights."""

from pathlib import Path

import pytest
import torch


@pytest.fixture
def loss(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import m_objective

    torch.manual_seed(4)
    return m_objective


def test_panels_are_independent_of_model_rng(loss):
    first = loss.evictions(4096, 17, 1, "cpu")
    torch.randn(999)
    second = loss.evictions(4096, 17, 1, "cpu")
    assert all(torch.equal(a, b) for a, b in zip(first, second, strict=True))
    assert not torch.equal(first.profiles, loss.evictions(4096, 17, 2, "cpu").profiles)
    p, s = first
    clean = ~(p.flatten(1).any(1) | s.flatten(1).any(1))
    frame = p[..., 0].all(-1) & s.all(-1)
    assert 0.46 < clean.float().mean() < 0.54
    assert 0.13 < frame.any(1).float().mean() < 0.20 and frame[:, -1].any()
    block = (~p.any((1, 2, 3))) & s.any((1, 2))
    assert block.any() and all(
        (v.all((1, 2)) | ~v.any((1, 2))).all() for v in s[block].split(loss.FAMILIES, -1)
    )
    band = p.any((1, 2, 3)) & ~s.any((1, 2))
    n = p[band, :, :, 0].sum(-1)
    assert band.any() and n.min() >= 12 and n.max() <= 24
    x, m = first.hide(torch.ones(4096, 10, 120, 2), torch.ones_like(s, dtype=torch.float32))
    assert torch.equal(torch.isnan(x[..., 0]), torch.isnan(x[..., 1]))
    assert torch.equal(s, torch.isnan(m))


def fixture(loss):
    target = loss.Targets(
        torch.randn(5, 10, 120, 2),
        torch.randn(5, 10, 120, 2),
        torch.randn(5, 10, 115),
        torch.randn(5, 10, 65, 65),
        torch.randn(5, 10, 3),
        torch.rand(5, 10, 8, 2) * 2 - 1,
    )
    for arr in target:
        arr[:2, :8] = float("nan")
    pred = loss.Output(
        *(torch.randn(*arr.shape, requires_grad=True) for arr in (*target[:3], torch.ones(5, 10, 259)))
    )
    objective = loss.Objective(
        torch.randn(256, 4225) / 65, torch.zeros(259), torch.ones(259), torch.ones(3), torch.ones(2)
    )
    return target, pred, objective


def test_accumulation_matches_full_batch_and_gradients(loss):
    target, pred, objective = fixture(loss)
    panel = loss.evictions(5, 17, 0, "cpu")
    denom = loss.counts(target, panel)
    parts = objective(pred, target, panel, denom)
    complete = parts.total()
    chunks = []
    for sl in (slice(0, 2), slice(2, 5)):
        sub = loss.Output(*(p[sl] for p in pred))
        chunks.append(objective(sub, target.take(sl), panel.take(sl), denom).total())
    torch.testing.assert_close(sum(chunks), complete)
    for a, b in zip(
        torch.autograd.grad(complete, pred), torch.autograd.grad(sum(chunks), pred), strict=True
    ):
        assert torch.isfinite(a).all()
        torch.testing.assert_close(a, b, rtol=2e-5, atol=1e-7)


def test_no_auxiliary_support_is_forecast_only(loss):
    target, pred, objective = fixture(loss)
    for arr in target[1:]:
        arr.fill_(float("nan"))
    masks = loss.evictions(5, 19, 3, "cpu")
    parts = objective(pred, target, masks, loss.counts(target, masks))
    assert parts.evicted == parts.equilibrium == 0 and parts.forecast > 0
    assert torch.isfinite(parts.total())
    parts.total().backward()
    assert pred.equilibrium.grad.count_nonzero() == 0


def test_eviction_hides_both_values_and_original_availability(loss):
    target, _, _ = fixture(loss)
    masks = loss.evictions(5, 19, 1, "cpu")
    old = masks.hide(target.profiles, target.sensors)
    for v, m in zip(target[1:3], masks, strict=True):
        v.copy_(torch.where(m, torch.where(torch.isfinite(v), float("nan"), 1e20), v))
    for a, b in zip(old, masks.hide(target.profiles, target.sensors), strict=True):
        torch.testing.assert_close(a, b, rtol=0, atol=0, equal_nan=True)
