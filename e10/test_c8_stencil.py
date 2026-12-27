"""Numerical checks for the local finite-difference and dynamic two-token edits."""

import csv
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from forecast.model import rotate
from torch.nn.functional import scaled_dot_product_attention

from . import c8, probe
from . import c8_formulas as laws
from . import c8_gates as gates
from . import c8_heads as hd
from . import c8_stencil as st
from . import c8_two as two


def test_adjacent_identity_and_prefix_causality():
    rng = torch.Generator().manual_seed(717)
    q, k, v = torch.randn(3, 10, 8, 32, dtype=torch.float64, generator=rng)
    t = torch.arange(8)
    mask = ((t[:, None] - t) == 0) | ((t[:, None] - t) == 1)
    y = two.adjacent(q, k, v)
    torch.testing.assert_close(
        y, scaled_dot_product_attention(q, k, v, attn_mask=mask), atol=1e-12, rtol=1e-12
    )
    torch.testing.assert_close(y[..., 0, :], v[..., 0, :])
    torch.testing.assert_close(
        y[..., -1, :], two.adjacent(q[..., -2:, :], k[..., -2:, :], v[..., -2:, :])[..., -1, :]
    )
    w = np.linspace(0.05, 0.4, 7)
    full = st.filter_values(v, w)
    for i in range(8):
        expected = v[:, i].clone()
        for j in range(i):
            expected += w[j] * (v[:, i - j - 1] - v[:, i])
        torch.testing.assert_close(full[:, i], expected)
        torch.testing.assert_close(st.filter_values(v[:, : i + 1], w), full[:, : i + 1])


def test_cached_replay_exact_edits_single_frame_values_and_hook_cleanup(monkeypatch):
    torch.manual_seed(22)
    # Exercise all temporal and residual paths without running the full spatial grid in CI.
    model = c8.model_template().eval().requires_grad_(False)
    model.grid = (4, 4, 4)
    monkeypatch.setattr(hd, "GRID", (2, 2, 2))
    model.position = torch.nn.ParameterList(p[:2] for p in model.position)
    for block in model.blocks:
        block.mix = torch.nn.Identity()
    args = (torch.randn(1, 8, 9, *model.grid), torch.randn(1, 11, *model.grid), torch.randn(1, 3))
    with torch.inference_mode():
        replay = st.capture(model, args)
        for trial in (np.zeros_like(replay.message), 0.9 * replay.lagged[0]):
            diff = replay.direct(args, trial) - replay.predict(trial)
            assert np.sqrt(np.mean(diff**2)) < 2e-6
        v = []
        for j in [-1, -2]:
            saved = {}
            with hd.hooks(model, saved, {}):
                c8.shortened(model, (args[0][:, j, None], *args[1:]), 1)
            v.append(saved[1].chunk(3, -1)[2][..., st.SL].reshape(-1, 32).numpy())
        np.testing.assert_allclose(v[1] - v[0], replay.isolated[0], atol=5e-6)
        repeat = (args[0][:, -1:].expand_as(args[0]), *args[1:])
        gate = gates.repeated_gate(model, repeat)
        saved = {}
        with hd.hooks(model, saved, {}):
            model(*repeat)
        q, k, _ = (a[..., st.SL].reshape(-1, 8, 32) for a in saved[1].chunk(3, -1))
        attn = model.blocks[1].time
        q, k = rotate(q, attn.cos, attn.sin), rotate(k, attn.cos, attn.sin)
        expected = ((q[:, -1:] * k[:, -2:]).sum(-1) / 32**0.5).softmax(-1)[:, 0]
        np.testing.assert_allclose(gate.ravel(), expected.numpy(), atol=2e-6)
        for ctx in (st.fixed(model, [0.9]), two.substitute(model)):
            with pytest.raises(RuntimeError, match="clean"), ctx:
                raise RuntimeError("clean")
        np.testing.assert_array_equal(model(*args)[0].numpy(), replay.forecast)


def test_transverse_difference_sign_boundaries_and_same_axis_control():
    x = np.arange(36)[:, None, None] * 0.2
    y = np.arange(24)[None, :, None] * np.pi / 12
    geo = probe.Geometry(0.2, np.pi / 12, np.ones((36, 24, 16)))
    phi = 3 * x + 0 * y
    actual, control = laws.drift_terms(geo, phi)
    f = np.sin(y) + x
    adv = laws.advect(f, actual, geo.dx, geo.dy)
    expected = -3 * probe.DT * np.cos(y) * np.sinc(1 / 12)
    np.testing.assert_allclose(adv, np.broadcast_to(expected, adv.shape), atol=1e-16)
    np.testing.assert_allclose(laws.advect(f, control, geo.dx, geo.dy), 3 * probe.DT, atol=1e-16)
    np.testing.assert_allclose(laws.advect(phi, actual, geo.dx, geo.dy), 0, atol=1e-16)


def test_energy_weighted_normal_equation_and_radial_map():
    rng = np.random.default_rng(16)
    d = rng.normal(size=(7, hd.PATCHES, 32))
    w = rng.random((8, hd.PATCHES))
    w /= w.sum(axis=0)
    r = rng.normal(size=(32, 32))
    actual = np.einsum("ip,ipd->pd", w[1:], d)
    stats = gates.contributions(actual, d[0], w, r)
    global_summary = gates.summary(stats.sum((0, 1)))
    expected = np.linalg.lstsq((d[0] @ r.T).reshape(-1, 1), (actual @ r.T).ravel(), rcond=None)[0][
        0
    ]
    assert global_summary["coefficient"] == pytest.approx(expected)
    assert global_summary["weighted"] + global_summary["older"] == pytest.approx(expected)
    coeff = gates.calibration(stats)
    assert coeff["global"] == pytest.approx(expected)
    np.testing.assert_array_equal(coeff["radial"][::-1], coeff["reversed"])
    rough = stats.sum((0, 1))
    for key in ("map", "radial", "regions"):
        trial = np.broadcast_to(coeff[key], hd.GRID).reshape(-1, 1) * d[0]
        assert (
            np.square((trial - actual) @ r.T).sum()
            <= rough[-1] * (1 - global_summary["recovery"]) + 1e-5
        )


def test_scalar_and_local_regression_including_intercept():
    rng = np.random.default_rng(90)
    d = rng.standard_normal((7, 90, 3))
    b = np.linspace(0.05, 0.3, 7)
    target = np.einsum("i,ijk->jk", b, d)
    g = laws.product(d, target, np.eye(3))
    np.testing.assert_allclose(laws.scalar_fits(g, {"b": tuple(range(7))})["b"], b)
    x = np.c_[np.ones(90), d[0] + 3, target]
    w = laws.affine(x.T @ x, np.arange(1, 4), output=3)
    np.testing.assert_allclose((x[:, :4] @ w).mean(0), target.mean(0), atol=1e-14)


def test_stencil_tables():
    root = Path(__file__).resolve().parents[1] / "results/E10/c8/stencil"
    info = json.loads((root / "summary.json").read_bytes())
    assert info["checkpoint"] == c8.CHECKPOINT and info["head"] == "B2.H11"
    assert info["max_direct_rms"] < 5e-5 and info["max_replay_rms"] < 5e-5
    assert set(st.ORIGINS).isdisjoint(gates.POSITIONS)

    def rows(name):
        with (root / f"{name}.csv").open() as f:
            return list(csv.DictReader(f))

    r = rows("replacements")
    assert tuple(a["rule"] for a in r) == laws.RULES
    assert tuple(a["rule"] for a in rows("gates")) == gates.RULES
    assert len(rows("feedback")) == 120 and len(rows("two")) == 40
    p = rows("radial")[0]
    assert p["panel"] == "pilot" and p["radial_patch"] == "all"
    assert float(p["coefficient"]) == pytest.approx(info["scalar_coefficients"]["lag1"][0])
    for row in rows("radial"):
        assert float(row["weighted"]) + float(row["older"]) == pytest.approx(
            float(row["coefficient"])
        )
