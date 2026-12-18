import pytest
import torch
from torch import nn

from forecast.model import AxialT, AxisAttention, patchify, rollout_loss, unpatchify
from forecast.smoke import check


@pytest.fixture(autouse=True)
def reproducible():
    torch.set_num_threads(1)
    torch.manual_seed(3)


def example():
    grid = (4, 6, 8)
    model = AxialT(grid=grid, width=24, heads=3, depth=2)
    batch = (torch.randn(2, 8, 9, *grid), torch.randn(2, 11, *grid), torch.randn(2, 3))
    return model, batch


def test_patches_preserve_native_axes_and_channel_order():
    x = torch.arange(2 * 9 * 36 * 24 * 16).view(2, 9, 36, 24, 16)
    patches = patchify(x)
    assert patches.shape == (2, 18, 12, 8, 72)
    assert torch.equal(patches[1, 6, 2, 4], x[1, :, 12:14, 4:6, 8:10].flatten())
    assert torch.equal(unpatchify(patches), x)
    with pytest.raises(ValueError):
        patchify(x[:, :, :35])


def test_default_model_count_and_projection_sharing():
    m = AxialT()
    assert sum(p.numel() for p in m.parameters()) == 3_618_696
    assert len({id(b.spatial) for b in m.blocks}) == 6
    assert sum(isinstance(layer, AxisAttention) for layer in m.modules()) == 12
    assert all(
        b.time.heads == b.spatial.heads == 6 and b.time.temporal and not b.spatial.temporal
        for b in m.blocks
    )
    tiny, inputs = example()
    calls = []
    tiny.blocks[0].spatial.register_forward_hook(lambda m, args, out: calls.append(args[1]))
    prediction = tiny(*inputs)
    assert calls == [2, 3, 4]
    assert prediction.shape == inputs[0][:, -1].shape


def test_spatial_attention_has_exact_line_support():
    layer = AxisAttention(12, 3)
    x = torch.randn(1, 8, 2, 3, 4, 12)
    y = x.clone()
    y[0, 3, 1, 1, 1, 0] += 10
    for axis in (2, 3, 4):
        delta = (layer(x, axis) - layer(y, axis)).abs().sum(-1)
        support = torch.zeros_like(delta, dtype=torch.bool)
        point = [0, 3, 1, 1, 1]
        point[axis] = slice(None)
        support[tuple(point)] = True
        assert torch.equal(delta > 0, support)


def test_temporal_causality_and_batch_isolation():
    model, (x, g, c) = example()
    original = model.encode(x, g, c)
    changed = x.clone()
    changed[1, 4:] = 10 * torch.randn_like(changed[1, 4:])
    encoded = model.encode(changed, g, c)
    assert torch.equal(encoded[0], original[0])
    assert torch.equal(encoded[1, :4], original[1, :4])
    assert not torch.equal(encoded[1, 4:], original[1, 4:])
    first = x.clone()
    first[:, 0] = 0
    assert not torch.equal(model(first, g, c), model(x, g, c))
    with pytest.raises(ValueError):
        model(x[:, 1:], g, c)


def test_real_model_gradients_and_recomputed_rollout():
    model, (x, g, c) = example()
    target = torch.randn_like(x[:, :3])
    initial = check(model, (x, g, c, target))
    gradients = [p.grad.clone() for p in model.parameters()]
    model.zero_grad(set_to_none=True)
    again = rollout_loss(model, x, g, c, target, recompute=True)
    again.backward()
    assert again.item() == initial["initial_loss"]
    for p, expected in zip(model.parameters(), gradients, strict=True):
        torch.testing.assert_close(p.grad, expected)


def test_feedback_is_differentiable_and_never_uses_truth():
    # y1 = w; y2 = w^2. The second gradient must flow through the first prediction.
    w = nn.Parameter(torch.tensor(2.0))
    x = torch.ones(1, 8, 9, 2, 2, 2)
    targets = torch.zeros_like(x[:, :2])
    targets[:, 0] = 7
    histories = []

    def step(h, g, c):
        histories.append(h)
        return w * h[:, -1]

    loss = rollout_loss(step, x, None, None, targets)
    loss.backward()
    assert torch.equal(histories[1][:, :7], x[:, 1:])
    assert (histories[1][:, -1] == 2).all()
    assert loss.item() == (25 + 16) / 2
    assert w.grad.item() == pytest.approx(-5 + 16)
