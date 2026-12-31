import numpy as np
import torch

from forecast.overlap import OverlapM, patchify, unpatchify
from forecast.stats import Scales, Transform
from forecast.training import contract


def test_pair_order_roundtrip_and_coverage():
    x = torch.arange(2 * 4 * 3 * 36 * 24 * 16, dtype=torch.float32)
    x = x.reshape(2, 4, 3, 36, 24, 16).requires_grad_()
    tokens = patchify(x)
    assert tokens.shape == (2, 4, 34, 12, 8, 24)
    for i, start in enumerate((*range(11), *range(12, 35))):
        expected = x[..., start : start + 2, 6:8, 14:16].flatten(-4)
        assert torch.equal(tokens[:, :, i, 3, 7], expected)
    assert torch.equal(unpatchify(tokens), x)
    tokens.sum().backward()
    counts = torch.full((36, 1, 1), 2.0)
    counts[[0, 11, 12, 35]] = 1
    assert torch.equal(x.grad, counts.expand_as(x))


def test_per_cell_fp32_average_and_gradient():
    # Adjacent even BF16 values have odd midpoints, representable only after promotion.
    values = 256 + 2 * torch.arange(68, dtype=torch.bfloat16)
    tokens = values.reshape(34, 1, 1, 2, 1).expand(34, 12, 8, 2, 4).flatten(-2).requires_grad_()
    result = unpatchify(tokens)
    assert result.dtype == torch.float32 and result.shape == (1, 36, 24, 16)
    expected = torch.tensor([256, *range(259, 296, 4), 298, 300, *range(303, 388, 4), 390])
    assert torch.equal(result, expected[:, None, None].expand_as(result))
    result.sum().backward()
    weights = torch.full_like(tokens, 0.5)
    weights[[0, 11], :, :, :4] = 1
    weights[[10, 33], :, :, 4:] = 1
    assert torch.equal(tokens.grad, weights)


def test_layout_contract_and_seeded_initialization():
    torch.manual_seed(17)
    net = OverlapM()
    torch.manual_seed(17)
    repeat = OverlapM()
    assert all(
        torch.equal(p, q) for p, q in zip(net.parameters(), repeat.parameters(), strict=True)
    )
    assert net.patch == (2, 2, 2) and net.tokens == (34, 12, 8)
    assert net.stripe_diagnostics and net.history == 4
    assert [tuple(p.shape) for p in net.position] == [(34, 192), (12, 192), (8, 192)]
    assert sum(p.numel() for p in net.parameters()) == 3_618_312

    def identity(n):
        return Transform(np.zeros(n), np.ones(n), np.zeros(n, dtype=bool))

    scales = Scales("pilot", ("fake",), identity(9), identity(11), identity(3))
    assert contract(net, scales, revision="test", settings={})["model"] == {
        "grid": (36, 24, 16),
        "width": 192,
        "heads": 6,
        "depth": 6,
        "variant": "faft-zero",
    }


def test_closed_halos_and_global_radial_attention():
    net = OverlapM()
    for block in net.blocks:
        att = block.mix.parallel
        assert att.closed == 11 and att.phase.shape == (11, 7) and (att.phase == 1).all()
        assert att.allowed.shape == (8, 10) and att.allowed[:, :8].all()
        assert att.allowed[0, 8] and att.allowed[-1, 9] and att.allowed[:, 8:].sum() == 2
        assert block.mix.binormal.middle.shape == (5, 3, 32, 32, 2)
    a = torch.randn(1, 1, 34, 12, 8, 96)
    lo, hi = att.halos(a).unbind(-2)
    torch.testing.assert_close(lo, a[:, :, :11, :, -1])
    torch.testing.assert_close(hi, a[:, :, :11, :, 0])

    x = torch.randn(1, 1, 34, 12, 8, 192, requires_grad=True)
    first_closed = net.blocks[0].mix(x)[0, 0, 0, 0, 0, 0]
    (grad,) = torch.autograd.grad(first_closed, x)
    assert grad[:, :, -1].abs().sum() > 0


def test_forward_backward():
    net = OverlapM()
    history = torch.randn(1, 4, 9, 36, 24, 16, requires_grad=True)
    geometry = torch.randn(1, 11, 36, 24, 16, requires_grad=True)
    controls = torch.randn(1, 3, requires_grad=True)
    result = net(history, geometry, controls)
    assert result.shape == (1, 9, 36, 24, 16) and torch.isfinite(result).all()
    result.square().mean().backward()
    for p in (history, geometry, controls, *net.parameters()):
        assert p.grad is not None and torch.isfinite(p.grad).all()
