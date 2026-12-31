from itertools import product

import pytest
import torch
from torch.nn import functional as F

from forecast import training
from forecast.conv_interp import ConvInterpM, interpolate
from forecast.data import GRID
from forecast.patches import PatchBlock, PatchM


def inputs(batch=1):
    return (
        torch.randn(batch, 4, 9, *GRID),
        torch.randn(batch, 11, *GRID),
        torch.randn(batch, 3),
    )


def sample(x, i, j, k):
    """Independent stencil reference. Each source radius sets its own z boundary."""
    nx, ny, nz = x.shape[-3:]
    i = i.clamp(0, nx - 1)
    k = torch.where(i < nx // 3, k % nz, k.clamp(0, nz - 1))
    return x[..., i, j % ny, k]


def test_conv_interp_m_keeps_seeded_patch_processor():
    torch.manual_seed(17)
    net = ConvInterpM()
    torch.manual_seed(17)
    ref = PatchM((2, 2, 2))
    assert net.history == 4 and net.grid == (36, 24, 16)
    assert net.patch == (2, 2, 2) and net.tokens == (18, 12, 8)
    assert net.variant == "faft-zero" and net.stripe_diagnostics
    assert net.encoder.out_features == 192 and len(net.blocks) == 6
    assert all(isinstance(b, PatchBlock) and b.time.heads == 6 for b in net.blocks)
    for key, value in ref.state_dict().items():
        if key.startswith(("position.", "blocks.", "norm.")):
            assert torch.equal(net.state_dict()[key], value)
    assert sum(p.numel() for p in net.encoder.parameters()) == 12_236
    assert sum(p.numel() for p in net.decoder.parameters()) == 3_897
    assert sum(p.numel() for p in net.parameters()) == 3_585_797
    h, g, c = inputs()
    for bad in ((h[:, :3], g, c), (h, g[:, :10], c), (h, g, c[:, :2])):
        with pytest.raises(ValueError, match="moment9"):
            net(*bad)


@torch.no_grad()
def test_encoder_group_layout_overlap_and_halos():
    net = ConvInterpM()
    enc = net.encoder
    h, g, c = inputs(2)
    for conv, groups in ((enc.dynamic, 9), (enc.geometry, 11)):
        assert conv.groups == groups and conv.stride == net.patch
        assert conv.kernel_size == (4, 4, 4)
        conv.weight.zero_()
        conv.bias.zero_()
        for tap in range(4):
            conv.weight[tap::4, 0, tap, tap, tap] = 1
    tokens = enc(h, g, c)
    assert tokens.shape == (2, 4, 18, 12, 8, 192)
    coords = torch.meshgrid(*(torch.arange(n) for n in net.tokens), indexing="ij")
    for tap in range(4):
        xyz = [2 * a + tap - 1 for a in coords]
        dyn = sample(h, *xyz).movedim(2, -1).repeat_interleave(4, dim=-1)
        geo = sample(g, *xyz).movedim(1, -1)[:, None]
        torch.testing.assert_close(tokens[..., tap:144:4], dyn)
        torch.testing.assert_close(
            tokens[..., 144 + tap : 188 : 4], geo.expand_as(tokens[..., :11])
        )
    ctrl = enc.controls(c)[:, None, None, None, None]
    torch.testing.assert_close(tokens[..., 188:], ctrl.expand_as(tokens[..., 188:]))


def test_interpolate_cell_centers_and_separatrix_adjoint():
    x = torch.randn(1, 2, 18, 12, 8, dtype=torch.float64, requires_grad=True)
    out = interpolate(x)
    assert out.shape == (1, 2, *GRID)
    coords = torch.meshgrid(*(torch.arange(n) for n in GRID), indexing="ij")
    ref = torch.zeros_like(out)
    for corner in product((0, 1), repeat=3):
        indices = [(a - 1) // 2 + b for a, b in zip(coords, corner, strict=True)]
        weight = 1
        for a, b in zip(coords, corner, strict=True):
            weight = weight * torch.where(a % 2 == b, 0.25, 0.75)
        ref += weight * sample(x.detach(), *indices)
    torch.testing.assert_close(out, ref)
    out[0, 0, 12, 0, 0].backward()
    expected = torch.zeros_like(x)
    for j, wy in ((11, 0.25), (0, 0.75)):
        expected[0, 0, 5, j, 7] = wy * 0.25 * 0.25
        expected[0, 0, 5, j, 0] = wy * 0.25 * 0.75
        expected[0, 0, 6, j, 0] = wy * 0.75
    assert torch.equal(x.grad, expected)


@torch.no_grad()
def test_decoder_latest_normalized_dynamic_groups_and_native_halos(monkeypatch):
    net = ConvInterpM()
    tokens = torch.randn(1, 4, *net.tokens, 192)
    monkeypatch.setattr(net, "encode", lambda *_: tokens)
    assert net.decoder.groups == 9 and net.decoder.kernel_size == (3, 3, 3)
    net.decoder.weight.zero_()
    net.decoder.bias.zero_()
    net.decoder.weight[:, 0, 0, 0, 0] = 1
    net.decoder.weight[:, 15, 2, 2, 2] = -1
    out = net(None, None, None)
    latest = F.layer_norm(tokens[:, -1], (192,))
    low = interpolate(latest[..., :144:16].movedim(-1, 1))
    high = interpolate(latest[..., 15:144:16].movedim(-1, 1))
    i, j, k = torch.meshgrid(*(torch.arange(n) for n in GRID), indexing="ij")
    ref = sample(low, i - 1, j - 1, k - 1) - sample(high, i + 1, j + 1, k + 1)
    torch.testing.assert_close(out, ref)


def test_fp32_bf16_mse_gradients_and_exact_replay():
    torch.manual_seed(358)
    mode = torch.get_deterministic_debug_mode()
    torch.use_deterministic_algorithms(True)
    try:
        net = ConvInterpM()
        restored = ConvInterpM()
        restored.load_state_dict(net.state_dict())
        batch = inputs()
        target = torch.randn(1, 1, 9, *GRID)
        with torch.no_grad():
            fp32 = net(*batch)
            with torch.autocast("cpu", dtype=torch.bfloat16):
                bf16 = net(*batch)
        assert fp32.shape == bf16.shape == (1, 9, *GRID)
        assert fp32.dtype == torch.float32 and bf16.dtype == torch.bfloat16
        assert (bf16.float() - fp32).norm() < 0.04 * fp32.norm()
        expected = F.mse_loss(bf16.float(), target[:, 0]).item()
        for model in (net, restored):
            args = [x.clone().requires_grad_() for x in batch]
            opt = torch.optim.SGD(model.parameters(), lr=1e-3)
            loss, norm = training.update(model, opt, (*args, target), bf16=True)
            assert loss == expected and norm > 0
            assert all(torch.isfinite(a.grad).all() and a.grad.norm() > 0 for a in args)
        for p, q in zip(net.parameters(), restored.parameters(), strict=True):
            assert torch.equal(p.grad, q.grad) and torch.equal(p, q)
    finally:
        torch.set_deterministic_debug_mode(mode)
