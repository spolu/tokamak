"""Synthetic H/I checks against the frozen NumPy drift and transport diagnostics."""

import numpy as np
import pytest
import torch
from e0 import floor, moment9

from forecast.data import GRID
from forecast.e5_inputs import restore_scales
from forecast.fghi_physics import Midplane
from freerun import radial


@pytest.fixture
def sample():
    rng = np.random.default_rng(42)

    def transform(mean, std):
        return {"mean": mean, "std": std, "constant": np.zeros(len(std), dtype=bool)}

    scales = restore_scales(
        {
            "markers": [],
            "fields": transform(
                [1e19, 8e18, 2e24, -1e23, 8e31, 3e28, 1e32, 4e28, 50],
                [1e19, 8e18, 4e24, 2e23, 3e31, 2e28, 4e31, 2e28, 10],
            ),
            "geometry": transform(
                [1.5, 2, 0, -0.3, 0.6] + [0] * 6, [1, 0.4, 1, 0.6, 0.7] + [1] * 6
            ),
            "controls": transform([0] * 3, [1] * 3),
        }
    )
    pred = torch.tensor(rng.uniform(-0.9, 0.9, (2, 9, *GRID)), dtype=torch.float32)
    geo = torch.tensor(rng.uniform(-1, 1, (2, 11, *GRID)), dtype=torch.float32)
    rms = rng.uniform(4e18, 2e19, (2, GRID[0]))
    axes = {
        "x": np.linspace(0, 0.12, GRID[0] + 1),
        "y": np.linspace(-0.1, 0.1, GRID[1] + 1),
        "z": np.linspace(-np.pi, np.pi, GRID[2] + 1),
    }
    y, z = axes["y"], axes["z"]
    physics = Midplane(scales, rms, y[1] - y[0], z[9] - z[7])
    return physics, pred, geo, scales, rms, axes


def test_per_frame_variance_and_signed_heat_match_e0(sample):
    physics, pred, geo, scales, rms, axes = sample

    def restore(x, transform):
        return x.numpy() * transform.std[:, None, None, None] + transform.mean[:, None, None, None]

    fields = restore(pred, scales.fields)
    geometry = restore(geo, scales.geometry)
    variance, heat = [], []
    for i, g in enumerate(geometry):
        native = dict(axes, jacobgeo=g[0], bmag=g[1], b_i=g[2:5], gij=g[5:])
        p = radial.midplane(fields[i : i + 1], native, np.arange(1, 35))
        # Feed E0 adjusted numerators, so division by n gives the regularized
        # quotient but the density multiplier in Gamma remains unchanged.
        x = p.fields.copy()
        n2 = x[:, :2] ** 2
        factor = n2 / (n2 + (0.05 * rms[:, 1:-1, None]) ** 2)
        for start in (2, 4, 6):
            x[:, start : start + 2] *= factor
        d = moment9.diagnostics(x, p.exb, p.grad_b)
        variance.append(
            [floor.average(floor.centered(d[t], p.weight) ** 2, p.weight) for t in ("Te", "Ti")]
        )
        heat.append(floor.conductive(d["Ti"], d["Gammai"], p.weight) / 1000)

    assert np.min(heat) < 0 < np.max(heat)
    h = physics.temperature_variance(pred, geo)
    q = physics.ion_heat(pred, geo)
    assert h.shape == (2, 2, 34) and q.shape == (2, 34)
    np.testing.assert_allclose(h.numpy(), variance, rtol=5e-6)
    np.testing.assert_allclose(q.numpy(), heat, rtol=1e-5, atol=1e-4)


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_fp32_autocast_and_deterministic_gradients_at_density_sign_change(sample, device):
    physics, pred, geo, *_ = sample
    # Both M0 channels have mean == std. These BF16 values straddle physical zero.
    pred[:, :2, :, :3, 8] = torch.tensor([-1.0, -1.0078125, -0.99609375])
    pred, geo = (t.to(device, torch.bfloat16) for t in (pred, geo))
    pred.requires_grad_()
    enabled = torch.are_deterministic_algorithms_enabled()
    warn = torch.is_deterministic_algorithms_warn_only_enabled()
    torch.use_deterministic_algorithms(True)
    try:
        for observable in (physics.temperature_variance, physics.ion_heat):
            with torch.autocast(device, dtype=torch.bfloat16):
                value = observable(pred, geo)
            assert value.dtype == torch.float32 and torch.isfinite(value).all()
            torch.testing.assert_close(value, observable(pred.float(), geo.float()), rtol=0, atol=0)
            grad = torch.autograd.grad(value.square().mean(), pred)[0]
            assert torch.isfinite(grad).all()
            assert grad[:, 1, 1:-1, 0, 8].count_nonzero()
            assert not grad[:, :, [0, -1]].count_nonzero()
            if observable == physics.ion_heat:
                assert not grad[:, :8:2].count_nonzero()
                for z in (7, 8, 9):
                    assert grad[:, 8, :, :, z].count_nonzero()
            else:
                assert grad[:, 0, 1:-1, 0, 8].count_nonzero()
                assert not grad[:, 8].count_nonzero()
    finally:
        torch.use_deterministic_algorithms(enabled, warn_only=warn)
