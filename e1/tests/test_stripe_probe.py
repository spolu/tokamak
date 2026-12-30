import numpy as np
import pytest
import torch
from results.E5.shaping.stripe import diagnose as d

from forecast.model import patchify, unpatchify
from stripe_probe import bridge_potential, intervention, probe, swap


def test_native_22_and_23_share_one_patch_without_an_index_swap():
    x = torch.arange(9 * 36 * 24 * 16).reshape(9, 36, 24, 16)
    patches = patchify(x)
    torch.testing.assert_close(patches[11, 3, 7], x[:, 22:24, 6:8, 14:16].flatten())
    torch.testing.assert_close(unpatchify(patches), x)
    torch.testing.assert_close(swap(swap(x, 1, 12), 1, 12), x)
    with pytest.raises(ValueError):
        swap(x, 1, 5)


def test_potential_counterfactual_preserves_moments_and_binormal_fluctuations():
    h = torch.randn(8, 9, 36, 24, 16, generator=torch.Generator().manual_seed(7))
    old = h.clone()
    out = bridge_potential(h)
    assert torch.equal(h, old) and torch.equal(out[:, :8], h[:, :8])
    diff = out[:, 8] - h[:, 8]
    assert not diff[:, :22].any() and not diff[:, 24:].any()
    torch.testing.assert_close(diff, diff.mean(2, keepdim=True).expand_as(diff))
    mean = out[:, 8].mean(2)
    torch.testing.assert_close(mean[:, 23], (mean[:, 21] + 2 * mean[:, 24]) / 3)


def test_joint_swap_control_moves_both_outputs_and_restores_positions():
    class PatchNet(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.position = torch.nn.ParameterList(
                [torch.nn.Parameter(torch.arange(18, dtype=torch.float))]
            )

        def forward(self, h, g, c):
            return h[:, -1] + g + self.position[0].repeat_interleave(2)[None, None, :, None, None]

    net = PatchNet().eval()
    pos = net.position[0].detach().clone()
    h = torch.randn(8, 9, 36, 24, 16, generator=torch.Generator().manual_seed(5))
    g = h[0]
    ctrl = torch.zeros(3)
    y = intervention(net, h, g, ctrl, "base")
    alt = intervention(net, h, g, ctrl, "joint")
    assert torch.equal(alt, swap(y, 1, 12))
    assert torch.equal(pos, net.position[0])
    calls = []
    list(probe(net, h, g, ctrl, "base", 2, lambda: calls.append(1)))
    assert len(calls) == 2


def test_sweep_includes_odd_even_and_boundary_pairs_without_favoring_a_phase():
    starts = np.arange(1, 34)
    x = np.ones((len(starts), 36))
    for row, k in zip(x, starts, strict=True):
        row[k : k + 2] = 0.2
    low, found = d.sweep(x)
    np.testing.assert_array_equal(found, starts)
    np.testing.assert_allclose(low, 0.2)
    with pytest.raises(ValueError, match="Ambiguous"):
        d.sweep(np.ones((1, 36)))
    with pytest.raises(ValueError, match="Undefined"):
        d.ratios(np.zeros(36))


def test_frame_ids_exclude_only_startup_for_late_onset():
    mask = np.zeros(1000, dtype=int)
    mask[99] = 1
    assert d.first(mask) is None
    mask[740] = 1
    assert d.first(mask) == 741
