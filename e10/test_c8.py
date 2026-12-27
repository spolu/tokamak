"""Synthetic and public-only checks for the eight-frame weight investigation."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from forecast.model import AxialT

from e0.omega import POLARIZATION
from e0.physics import EV

from . import c8, c8_control, c8_polarization, probe
from .xl import temporal_gates


def test_spatial_contrast_delete_and_equal_displacement_controls():
    rng = np.random.default_rng(42)
    w = rng.normal(size=(25, 72))
    cut, *others = c8_control.controls(w, draws=3)
    q = probe.potential_basis("x", "y")
    np.testing.assert_allclose(cut @ q, 0, atol=1e-13)
    inputs = rng.normal(size=(72, 23))
    removed = (w - cut) @ inputs
    for other in others:
        shift = (w - other) @ inputs
        np.testing.assert_allclose(np.linalg.norm(shift, axis=0), np.linalg.norm(removed, axis=0))
        np.testing.assert_allclose(removed.T @ shift, 0, atol=1e-12)
    model = AxialT(grid=(2, 2, 2), history=8, width=12, depth=1, heads=3)
    w0 = model.encoder.weight.detach().clone()
    with (
        torch.inference_mode(),
        pytest.raises(RuntimeError, match="test restoration"),
        c8.without_gradients(model),
    ):
        edited = model.encoder.weight.double().numpy()
        np.testing.assert_allclose(edited @ q, 0, atol=1e-7)
        np.testing.assert_allclose(
            edited @ probe.potential_basis("z"),
            w0.numpy() @ probe.potential_basis("z"),
            atol=1e-7,
        )
        raise RuntimeError("test restoration")
    torch.testing.assert_close(w0, model.encoder.weight, atol=0, rtol=0)


def test_self_only_equals_shortened_at_latest_query():
    torch.manual_seed(48)
    model = AxialT(grid=(2, 2, 2), history=8, width=12, depth=3, heads=3).eval()
    args = torch.randn(1, 8, 9, 2, 2, 2), torch.randn(1, 11, 2, 2, 2), torch.randn(1, 3)
    with torch.inference_mode():
        first = model(*args)
        suffix = c8.shortened(model, args, 1)
        with temporal_gates(model, -torch.ones(3, 3)):
            gated = model(*args)
        torch.testing.assert_close(gated, suffix, atol=2e-6, rtol=1e-5)
        torch.testing.assert_close(first, model(*args))
        assert model.history == 8
        assert not torch.allclose(first, suffix)


def test_density_edit_keeps_common_or_difference_exactly():
    states = np.random.default_rng(32).normal(size=(9, 2, 6, 2))
    x = torch.zeros(1, 8, 9, 2, 6, 2)
    std = np.arange(1, 10, dtype=float)
    edits = dict(c8.density_edits(x, states, std, 0.1))
    assert set(edits) == {"difference", "common"}
    torch.testing.assert_close(abs(edits["difference"]), abs(edits["common"]))
    for key, v in edits.items():
        assert v[:, :-1].count_nonzero() == 0 and v[:, :, 2:].count_nonzero() == 0
        left, right = v[0, -1, :2].numpy() * std[:2, None, None, None]
        np.testing.assert_allclose(left, (-1 if key == "difference" else 1) * right)
        np.testing.assert_allclose(right.mean(axis=1), 0, atol=1e-8)
        np.testing.assert_allclose(
            right, probe.fluctuations(states[1] - states[0]) * 0.05, atol=1e-8
        )


def test_polarization_diagonal_and_mixed_terms():
    # phi=x^2+x sin(y). Central y differences give known discrete Fourier multipliers.
    dx, dy = 0.05, 2 * np.pi / 24
    x = np.arange(14)[:, None, None] * dx
    y = np.arange(24)[None, :, None] * dy
    phi = x**2 + x * np.sin(y)
    jac = np.full_like(phi, 1.3)
    gij = np.zeros((6, *phi.shape))
    gij[0] = 1.7
    gij[1] = 0.4
    gij[3] = 2.5
    lap = (
        2 * 1.7
        - 2.5 * x * np.sin(y) * 4 * np.sin(dy / 2) ** 2 / dy**2
        + 0.8 * np.cos(y) * np.sin(dy) / dy
    )
    got = c8_polarization.polarization(phi, jac, gij, dx, dy)
    np.testing.assert_allclose(got * EV / POLARIZATION, -lap[1:-1], atol=2e-12)
    np.testing.assert_allclose(c8_polarization.polarization(phi * 0 + 17, jac, gij, dx, dy), 0)


def test_frozen_c8_readout():
    report = Path(__file__).resolve().parents[1] / "results/E10/c8/summary.json"
    summary = json.loads(report.read_bytes())
    assert summary["checkpoint"] == c8.CHECKPOINT and summary["runs"] == 16
    assert tuple(summary["origins"]) == c8.ORIGINS
    assert summary["replay_rms"]["max"] < 5e-5 and summary["validation"]["max_self_rms"] < 5e-5
    w = summary["weights"]
    assert w["overlap"]["potential"] + w["overlap"]["difference"] == pytest.approx(0.94963648)
    assert sum(w["decoder_fraction"]) == pytest.approx(1)
    assert sum(w["input_fraction"]) == pytest.approx(1)
    assert set(summary["validation"]["error"]) == {
        "full",
        "persist",
        "no_xy",
        "suffix_1",
        "suffix_2",
        "suffix_4",
        *(f"block_{j}" for j in range(1, 7)),
    }
