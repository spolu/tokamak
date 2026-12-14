import pytest
import torch
from torch.nn import functional as F

from tokop.data.manufactured import STATS, fixture
from tokop.data.windows import PROFILES, features, normalization
from tokop.metrics.scores import masked_loss
from tokop.models.operator import ABLATIONS, Fourier, Operator, interpolation, smooth_inputs
from tokop.run import build_model


@pytest.mark.parametrize("kind", ["fno", "local", "attention", "cnn_lstm", *ABLATIONS])
def test_rollout_gradient(kind):
    w = fixture(2)
    model = build_model(kind)
    x, mask, controls, coords = features(w, STATS, "benchmark_replay")
    x.requires_grad_()
    pred = model(x, mask, controls, coords)
    assert pred.shape == (2, 10, 120, 2)
    pred[:, -1].square().mean().backward()
    assert x.grad.abs().sum() > 0
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


def test_no_local_wrap_or_future_step_actuation():
    w = fixture(1)
    model = Operator("local")
    x, mask, trace, coords = features(w, STATS, "benchmark_replay")
    orig = model(x, mask, trace, coords)
    x[:, 0] += 10
    changed = model(x, mask, trace, coords)
    torch.testing.assert_close(orig[:, :, -1], changed[:, :, -1])
    assert not torch.equal(orig[:, 0, 0], changed[:, 0, 0])
    trace[:, -20:] += 10
    torch.testing.assert_close(changed[:, :-1], model(x, mask, trace, coords)[:, :-1])


def test_spectral_axis_and_reflected_endpoints():
    model = Operator("fno")
    assert sum(m.spectral.numel() for m in model.modules() if isinstance(m, Fourier)) == 98304
    block = model.step.mix[0]
    with torch.no_grad():
        block.pointwise.weight.zero_()
        block.pointwise.bias.zero_()
        block.spectral.zero_()
        block.spectral[..., 0] = torch.eye(32)
    x = torch.zeros(1, 120, 32)
    x[:, 1, 0] = 2
    x[:, -2, 1] = 3
    padded = torch.cat((x[:, 1:9].flip(1), x, x[:, -9:-1].flip(1)), 1)
    fourier = torch.fft.rfft(padded, dim=1)
    fourier[:, 12:] = 0
    expected = F.gelu(torch.fft.irfft(fourier, dim=1)[:, 8:-8])
    torch.testing.assert_close(block(x), expected)


def test_fixed_filter_respects_missing_cells_and_constants():
    x = torch.full((2, 120, 2), 3.0)
    mask = torch.ones_like(x)
    mask[0, 10:60, 1] = 0
    mask[1] = 0
    x[mask == 0] = 99
    torch.testing.assert_close(smooth_inputs(x, mask), 3 * mask)
    x[0, 0, 0] += 100
    y = smooth_inputs(x, mask)
    assert 3 < y[0, 1, 0] < y[0, 0, 0] < x[0, 0, 0]
    torch.testing.assert_close(y[0, :, 1], 3 * mask[0, :, 1])


def test_control_receptive_fields():
    tensors = features(fixture(1), STATS, "benchmark_replay")
    x, *rest = tensors
    for name, radius in (("pointwise", 0), ("local", 4), ("dilated", 15)):
        model = Operator(name)
        x.requires_grad_()
        y = model(x, *rest)[0, 0, 60, 0]
        grad = torch.autograd.grad(y, x)[0][0, :, 0]
        # Compare on the uniform grid; suppress float roundoff from native-grid projection.
        reach = (grad.abs() > 1e-7).nonzero().flatten()
        assert (reach.min(), reach.max()) == (60 - radius, 60 + radius)


@pytest.mark.parametrize("kind,modes", [("pointwise", 0), ("fno1", 1), ("fno4", 4), ("fno24", 24)])
def test_mode_count(kind, modes):
    model = Operator(kind)
    assert sum(p.numel() for p in model.parameters()) == 8082 + 8192 * modes


def test_irregular_grid():
    src = torch.tensor([[0.0, 0.1, 0.2, 1.0]])
    dst = torch.tensor([[0.0, 0.5, 1.0]])
    torch.testing.assert_close(interpolation(src, dst)(src[..., None]), dst[..., None])


def test_overfit_noiseless_pulse():
    w = fixture(1)
    features_ = features(w, STATS, "benchmark_replay")
    m, s = normalization(STATS, PROFILES)
    y = torch.tensor((w.target_y - m) / s, dtype=torch.float32)
    model = Operator("fno")
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    for i in range(101):
        optimizer.zero_grad()
        loss = masked_loss(model(*features_), y)
        if i == 0:
            initial = loss.item()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
    assert loss.item() < min(0.006, initial * 0.1)
