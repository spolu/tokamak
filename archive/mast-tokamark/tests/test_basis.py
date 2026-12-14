"""Check the real-basis controls independently of any MAST measurements."""

from pathlib import Path

import pytest
import torch
import torch.nn.functional as F


@pytest.fixture
def b(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import basis

    return basis


@pytest.mark.parametrize("name", ["fno12", "cosine", "scattered", "random", "haar", "learned"])
def test_dc_orthonormality_and_effective_ranks(b, name):
    q = b.basis(name, 17)
    m = 18 if name == "learned" else 23
    torch.testing.assert_close(q.T @ q, torch.eye(m, dtype=q.dtype), atol=1e-12, rtol=0)
    torch.testing.assert_close(q[:, 0], torch.full_like(q[:, 0], 136**-0.5))
    model = b.build(name, 17, b.config(name)["architecture"])
    for row in b.ranks(model, name, 1e-6):
        assert row["analysis"]["rank"] == row["synthesis"]["rank"] == m
    if name in ("random", "learned", "scattered"):
        assert not torch.equal(q, b.basis(name, 18))
        torch.testing.assert_close(q, b.basis(name, 17), rtol=0, atol=0)


def test_scattered_uses_same_dct_and_matched_initialization(b):
    k = b.frequencies("scattered", 17)
    assert len(set(k.tolist())) == 22 and k.min() > 0 and 22 < k.max() < 136
    q = b.basis("scattered", 17)
    torch.testing.assert_close(
        q[:, 1:],
        torch.cos(torch.pi * (torch.arange(136, dtype=q.dtype)[:, None] + 0.5) * k / 136) / 68**0.5,
    )
    models = [
        b.build(n, 17, b.config(n)["architecture"])
        for n in ("cosine", "scattered", "haar", "random", "learned", "fno12")
    ]
    for model in models[1:]:
        assert torch.equal(model.step.lift.weight, models[0].step.lift.weight)
        assert torch.equal(model.change.weight, models[0].change.weight)
        assert torch.equal(model.step.mix[3].pointwise.weight, models[0].step.mix[3].pointwise.weight)
    for model in models[1:-1]:
        w = model.step.mix[0].weight
        assert torch.equal(w, models[0].step.mix[0].weight[: len(w)])
    assert [sum(p.numel() for p in m.parameters()) for m in models] == [102290] * 4 + [101394, 106386]


def test_fft_projection_matches_explicit_cosine_sine(b):
    block = b.build("fno12", 17, b.config("fno12")["architecture"]).step.mix[0].double()
    x = torch.randn(3, 120, 32, dtype=torch.float64, requires_grad=True)
    q = b.basis("fno12", 17)
    padded = F.pad(x.transpose(1, 2), (8, 8), mode="reflect")
    coeff = (padded @ q).transpose(1, 2)
    projected = torch.zeros_like(coeff)
    w = block.spectral
    projected[:, 0] = coeff[:, 0] @ w[0, :, :, 0]
    for i in range(1, 12):
        c, s = coeff[:, 2 * i - 1], coeff[:, 2 * i]
        r, t = w[i].unbind(-1)
        projected[:, 2 * i - 1] = c @ r + s @ t
        projected[:, 2 * i] = s @ r - c @ t
    torch.testing.assert_close(
        block(x), F.gelu(block.pointwise(x) + q[8:-8] @ projected), atol=1e-12, rtol=1e-12
    )
    block(x).square().sum().backward()
    assert block.spectral.grad[0, :, :, 1].count_nonzero() == 0


def test_learned_maps_are_independent_normalized_and_trainable(b):
    model = b.build("learned", 17, b.config("learned")["architecture"])
    x = torch.randn(3, 120, 32)
    block = model.step.mix[0]
    assert block.analysis is not block.synthesis
    with torch.no_grad():
        block.synthesis.mul_(4)
    a, z = block.directions()
    torch.testing.assert_close(a, z)
    block(x).square().mean().backward()
    assert all(p.grad.norm() > 0 for p in (block.analysis, block.synthesis, block.weight))
    assert model.step.mix[1].analysis.grad is None
