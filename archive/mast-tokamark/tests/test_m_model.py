"""M-1 architecture and causal isolation with no raw diagnostic data."""

from pathlib import Path

import pytest
import torch
import torch.nn.functional as F


@pytest.fixture
def model(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import m_model

    torch.manual_seed(17)
    return m_model


def example():
    x = torch.randn(2, 10, 120, 2)
    s = torch.randn(2, 10, 115)
    r = torch.linspace(0.3, 1.49, 120).square().expand(2, -1)
    trace = torch.randn(2, 220, 4)
    t = (torch.arange(220, dtype=torch.float64) - 20)[None, :, None].expand_as(trace) * 0.00025
    cut = torch.zeros(2, dtype=torch.float64)
    x[0] = s[0] = float("nan")
    trace[:, 100:104] = float("nan")
    return x, s, r, trace, t, cut


def test_sizes_and_seed_control(model):
    models = {}
    for arm, n in zip("ABCD", [844848, 842928, 843120, 843312], strict=True):
        torch.manual_seed(19)
        net = model.Maximal(arm, "P")
        assert sum(p.numel() for p in net.parameters()) == n
        models[arm] = net.state_dict()
    for name, p in models["C"].items():
        others = "AB" if name.startswith("spatial.") else "D" if name.startswith("temporal.") else "ABD"
        assert all(torch.equal(p, models[k][name]) for k in others)


@pytest.mark.parametrize("arm", list("ABCD"))
def test_all_missing_origin_and_backward(model, arm):
    net = model.Maximal(arm, "P")
    out = net(*example())
    assert [tuple(y.shape) for y in out] == [
        (2, 10, 120, 2),
        (2, 10, 120, 2),
        (2, 10, 115),
        (2, 10, 259),
    ]
    assert all(torch.isfinite(y).all() for y in out)
    sum(y.square().mean() for y in out).backward()
    for name, p in net.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), name
    if arm != "D":
        assert net.spatial[0].weight.grad[0, ..., 1].count_nonzero() == 0


@pytest.mark.parametrize("arm", list("ABCD"))
@torch.no_grad()
def test_no_future_observation_or_control_leakage(model, arm):
    x, s, r, a, t, cut = example()
    past = model.Maximal(arm, "P").eval()
    replay = model.Maximal(arm, "PF").eval()
    replay.load_state_dict(past.state_dict())
    baseline = past(x, s, r, a, t, cut)
    full = replay(x, s, r, a, t, cut)
    assert not torch.equal(full.forecast, baseline.forecast)
    for left, right in zip(baseline[1:], full[1:], strict=True):
        assert torch.equal(left, right)
    flip = lambda v: torch.where(torch.isfinite(v), float("nan"), 10.0)
    a1 = a.clone()
    a1[:, 20:] = flip(a1[:, 20:])
    assert torch.equal(baseline.forecast, past(x, s, r, a1, t, cut).forecast)
    a1[:, 20:100] = a[:, 20:100]
    changed = replay(x, s, r, a1, t, cut)
    assert torch.equal(full.forecast[:, :4], changed.forecast[:, :4])
    assert not torch.equal(full.forecast[:, 4:], changed.forecast[:, 4:])
    x[:, 6:] = flip(x[:, 6:])
    s[:, 6:] = flip(s[:, 6:])
    modified = past(x, s, r, a, t, cut)
    for left, right in zip(baseline[1:], modified[1:], strict=True):
        assert torch.equal(left[:, :6], right[:, :6])
        assert not torch.equal(left[:, 6:], right[:, 6:])


def test_rotary_relative_positions_and_qk_normalization(model):
    attn = model.Attention(temporal=True)
    keys = torch.randn(1, 1, 5, 24).expand(1, 10, 5, 24)
    queries = torch.randn_like(keys[:, :1]).expand_as(keys)
    q = attn.rotate(attn.qnorm(queries))
    k = attn.rotate(attn.knorm(keys))
    dots = (q[:, 1:] * k[:, :-1]).sum(-1)
    torch.testing.assert_close(dots, dots[:, :1].expand_as(dots), atol=5e-6, rtol=1e-5)
    assert not torch.allclose(dots, (q[:, 1:] * k[:, 1:]).sum(-1))
    torch.testing.assert_close(q.square().mean(-1), torch.ones_like(q[..., 0]), atol=1e-5, rtol=0.0)


def test_history_stack_is_exact_prefix_projection(model):
    stack = model.Stack()
    x = torch.randn(4, 10, 120)
    g = torch.randn(4, 10, 5)
    actual = stack(x, g)
    for i in range(10):
        prefix = x.clone()
        prefix[:, i + 1 :] = 0
        out = model.gate(stack.out(F.gelu(stack.project(prefix.flatten(1)))), g[:, i])
        torch.testing.assert_close(actual[:, i], out, atol=1e-6, rtol=1e-5)
