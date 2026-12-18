"""Synthetic tests. No credentials, real histories, or GPU required."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from forecast.model import AxialT, patchify

from .ablate import CHECK_OFFSETS, TARGET, mask_for, triples
from .circuit import head_response, trace
from .experiment import Forecast
from .parity import offsets
from .probe import (
    GRID,
    HISTORY,
    OFFSETS,
    PHI,
    Geometry,
    directions,
    drive,
    fluctuations,
    inspect,
    interventions,
    moments,
    potential_basis,
    sensitivity,
    split_pair,
)
from .rule import compare, followup, remaining, translate


def test_encoder_basis_and_reversion():
    q = potential_basis("x", "y")
    np.testing.assert_allclose(directions().T @ directions(), np.eye(8), atol=1e-14)
    for i in (0, 1):
        field = torch.zeros(9, 2, 2, 2, dtype=torch.float64)
        field[PHI] = torch.tensor([1, -1]).reshape((2, 1, 1) if i == 0 else (1, 2, 1))
        np.testing.assert_allclose(patchify(field).flatten().numpy() / np.sqrt(8), q[:, i])
    rng = np.random.default_rng(116)
    init = rng.normal(size=(192, 72))
    weight = init + rng.normal(size=(192, 72))
    edits = dict(interventions(weight, init))
    changes = weight - edits["xy_pair"]
    np.testing.assert_allclose(edits["xy_pair"] @ q, init @ q, atol=1e-13)
    np.testing.assert_allclose(changes @ potential_basis("z", "mean"), 0, atol=1e-13)
    for name, value in edits.items():
        if name.startswith("null"):
            # Entire input Gram matrices agree: equal change size on *any* token.
            np.testing.assert_allclose(
                (weight - value).T @ (weight - value), changes.T @ changes, atol=1e-12
            )
            np.testing.assert_allclose(changes.T @ (weight - value), 0, atol=1e-12)
    assert inspect(changes)["plane_overlap"] == pytest.approx(1)


def test_transverse_sign_and_control():
    geo = Geometry(1, 1, np.ones(GRID))
    x, y, _ = np.indices(GRID)
    waves = np.sin(y * 2 * np.pi / 24)
    p = np.repeat((x + waves)[None], 9, axis=0)
    # Positive x gradient -> positive velocity along y, negative Eulerian change at y=0.
    z = geo.tangent(p, x, 0)
    assert z[0, 6, 0, 0] < 0
    # Positive y gradient -> negative velocity along x.
    np.testing.assert_allclose(geo.tangent(p, waves, 1)[:, 1:-1], -z[:, 1:-1], atol=1e-17)
    assert np.max(abs(geo.tangent(p, np.ones(GRID), 0))) == 0
    np.testing.assert_allclose(
        sensitivity(moments(-3 * z, z)), np.broadcast_to([-3, -1], (2, 9, 2))
    )
    with pytest.raises(ValueError):
        sensitivity(moments(z * 0, z))
    for axis in (0, 1):
        v = drive(axis)
        avg, diff = split_pair(v, axis)
        np.testing.assert_allclose(avg + diff, v)
        assert np.vdot(avg, diff) == pytest.approx(0, abs=1e-12)


def test_temporal_cut_and_head_accounting():
    torch.manual_seed(34)
    # Keep full native grid for the 1.5 V probe, use a small model.
    model = AxialT(width=12, heads=3, depth=2).eval().requires_grad_(False)
    x = torch.randn(1, HISTORY, 9, *GRID)
    g = torch.randn(1, 11, *GRID)
    c = torch.randn(1, 3)
    metric = Geometry(0.003, 0.008, np.full(GRID, 0.45))
    f = Forecast(model, "cpu", x[0].numpy(), g[0].numpy(), c[0].numpy(), 140.0)
    result = head_response(f, metric)
    assert result["blocked_max_abs"] < 1e-5
    assert result["head_projection"].sum() / result["denominator"] == pytest.approx(
        result["lag_projection"][1] / result["denominator"], abs=5e-4
    )
    torch.testing.assert_close(
        trace(model, x, g, c, replace=mask_for(model, (), "cpu"))[0], model(x, g, c)
    )
    full = torch.ones(2, 3, dtype=torch.bool)
    changed = x.clone()
    changed[:, :-1] = torch.randn_like(changed[:, :-1])
    torch.testing.assert_close(
        trace(model, x, g, c, replace=full)[0], trace(model, changed, g, c, replace=full)[0]
    )
    assert len(set(triples())) == 90 and TARGET in set(triples())
    assert all(not m._forward_hooks and not m._forward_pre_hooks for m in model.modules())


def test_translation_and_panel_separation():
    x = np.random.default_rng(7).normal(size=(9, *GRID))
    np.testing.assert_allclose(
        translate(x, np.ones((36, 1, 16))), np.roll(x, 1, axis=-2), atol=1e-13
    )
    np.testing.assert_allclose(fluctuations(x).mean(-2), 0, atol=1e-14)
    frame = np.arange(530)
    eligible = frame[7:-1]
    free = remaining(eligible)
    spans = eligible[-np.array((*OFFSETS, *CHECK_OFFSETS))]
    assert np.min(np.abs(free[:, None] - spans)) >= 9
    assert np.isin(eligible[-offsets(frame)], free).all()


def test_batched_rule_matches_individual():
    # Keep just three unused origins, to test the vectorized time and field axes.
    from . import rule

    rng = np.random.default_rng(102)
    fields = rng.normal(size=(13, 9, *GRID)).astype("f4")
    run = SimpleNamespace(frame=np.arange(13), fields=fields)
    g = Geometry(0.003, 0.008, np.full(GRID, 0.5))
    scale = SimpleNamespace(mean=np.zeros(9), std=np.ones(9))
    k = np.arange(1, 9) / 36
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(rule, "remaining", lambda x: x[:3])
        v = followup(run, g, {"fields": scale}, k)
    rows = [compare(fields[j : j + 8], fields[j + 8].astype("f8"), g, 1, k) for j in range(3)]
    for name in ("copy", "zero", "instant", "kernel", "static_gain", "reversed"):
        np.testing.assert_allclose(v["mse"][name], np.mean([z[name][:, 0] for z in rows], axis=0))
