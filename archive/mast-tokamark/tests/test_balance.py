import pytest
import torch

from tokop.data.manufactured import pulse
from tokop.models.shell import FaceFlows
from tokop.physics.balance import DT, advance, diffuse, inventories, profiles


def test_closed_exchange_and_face_gradients():
    state = torch.tensor([[2.0, 4.0], [1.0, 1.0]], dtype=torch.float64)
    face = torch.tensor([[0.5, -0.5]], dtype=state.dtype, requires_grad=True)
    after, limited = advance(state, face, 0.0, torch.zeros_like(state[0]))
    assert limited == 0
    torch.testing.assert_close(after - state, DT * torch.cat((-face, face)), rtol=1e-10, atol=1e-15)
    for i, sign in enumerate([-1.0, 1.0]):
        (grad,) = torch.autograd.grad(after[i].sum(), face, retain_graph=True)
        torch.testing.assert_close(grad, torch.full_like(face, sign * DT))


def test_zero_flux_limiter_and_open_system():
    state = torch.ones(3, 2, dtype=torch.float64)
    outer = torch.zeros_like(state[0])
    after, _ = advance(state, diffuse(state, state[:, 0], 1.0), 0.0, outer)
    torch.testing.assert_close(after, state)
    faces = torch.tensor([[-1e5, 1e5], [1e5, -1e5]], dtype=state.dtype)
    after, limited = advance(state, faces, state, outer + 2)
    assert limited == 4 and after.min() > 0
    torch.testing.assert_close(after.sum(0), state.sum(0) + DT * (state.sum(0) - 2), rtol=1e-10, atol=0)
    with pytest.raises(ValueError):
        advance(state, faces, state, outer + 1e4)


def test_manufactured_pulse_moves_outward():
    states, volume, source, outer = pulse(1)
    assert torch.isfinite(states).all() and states.min() > 0
    torch.testing.assert_close(inventories(profiles(states, volume), volume), states, rtol=1e-10, atol=0)
    expected = states[:, :-1].sum(-2) + DT * (source.sum(-2) - outer[:, None])
    torch.testing.assert_close(states[:, 1:].sum(-2), expected, rtol=1e-10, atol=0)

    # A localized excess must move one face per step, not appear at the opposite edge.
    excess = torch.zeros(1, 64, 2, dtype=torch.float64)
    excess[:, 0, 1] = 100.0
    state = torch.ones_like(excess) * volume[:, None] + excess
    for i in range(1, 11):
        state, _ = advance(state, diffuse(state, volume, 2.0), 0.0, torch.zeros_like(outer))
        assert state[0, i, 1] > volume[i]
        torch.testing.assert_close(state[0, i + 1 :, 1], volume[i + 1 :], rtol=1e-10, atol=0)


def test_learned_face_balance():
    states, volume, source, outer = pulse(2)
    model = FaceFlows("local").double()
    r = ((torch.arange(64, dtype=torch.float64) + 0.5) / 64).expand(2, -1)
    trace = torch.randn(2, 220, 8, dtype=torch.float64)
    pred, _ = model.rollout(states[:, 0], volume, r, trace, source, outer[:, None].expand(-1, 10, -1))
    torch.testing.assert_close(pred.sum(-2), states[:, 1:].sum(-2), rtol=1e-10, atol=0)
    assert pred.min() > 0
    profiles(pred[:, -1], volume)[..., 0].mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
