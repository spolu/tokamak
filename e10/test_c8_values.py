"""Synthetic and frozen checks for E10-C8-V, independent of simulation data."""

import csv
import json
from pathlib import Path

import numpy as np
import pytest
from forecast.stats import Transform

from . import c8, probe
from . import c8_heads as hd
from . import c8_kinetic as kn
from . import c8_value_fit as fit
from . import c8_value_replay as replay
from . import c8_value_space as spatial
from . import c8_value_spectral as ring
from . import c8_values as v


def test_spatial_features_units_and_periodic_derivatives():
    n = np.arange(36)[:, None, None]
    y = np.arange(24)[None, :, None] * np.pi / 12
    z = np.arange(16)[None, None, :]
    o = np.ones(hd.data.GRID)
    g = v.Grid(0.5, np.pi / 12, 2, o, o, np.stack((o, o * 0, o)))
    raw = np.zeros((1, 9, *o.shape))
    raw[0, 0] = (2 + n) * 1e19
    raw[0, 1] = (4 + n) * 1e19
    raw[0, 2] = (2 * z) * 1e25
    raw[0, 3] = 3e23
    raw[0, 5] = 10e27
    raw[0, 7] = 2e27
    raw[0, 8] = np.sin(y) + n
    x = v.physical(raw, g)[0]
    dy = np.cos(y) * np.sinc(1 / 12)
    for key, expected in [
        ("common", 3 + n),
        ("imbalance", 2),
        ("dn_dx", 2),
        ("dn_dy", 0),
        ("Ex", -2),
        ("Ey", -dy),
        ("vx", -dy),
        ("vy", 2),
        ("dz_M1e", 1),
        ("anisotropy_i", (4 + n) * 9 - 9),
        ("adv_elc_M0", 4e-6 * dy),
    ]:
        np.testing.assert_allclose(
            x[:, v.columns([key])], kn.patch((o * expected)[None]), atol=1e-12
        )


def test_physical_density_phase_edits():
    class Scales:
        fields = Transform(np.zeros(9), np.ones(9), np.zeros(9, dtype=bool))

    x = np.random.default_rng(815).normal(size=(2, 9, 2, 24, 2))
    a = v.changed(x, "common", Scales)
    b = v.changed(x, "charge", Scales)
    moved = np.roll(x, 12, axis=-2)
    for sign, identity, other in [(1, b, a), (-1, a, b)]:
        np.testing.assert_allclose(
            identity[:, 0] + sign * identity[:, 1], x[:, 0] + sign * x[:, 1], atol=3e-7
        )
        np.testing.assert_allclose(
            other[:, 0] + sign * other[:, 1], moved[:, 0] + sign * moved[:, 1], atol=3e-7
        )
    delta = v.changed(x, "charge_phi", Scales)
    np.testing.assert_array_equal(delta[:, :8], b[:, :8])
    np.testing.assert_allclose(delta[:, 8], moved[:, 8])
    np.testing.assert_array_equal(v.changed(x, "all", Scales), moved.astype("f4"))


def test_contrast_correlations_are_empirical_cosines_and_sign_pinned():
    rng = np.random.default_rng(66)
    data = rng.normal(size=(500, v.N + 32))
    gram = data.T @ data
    params = fit.train(gram)
    corr = fit.correlations(gram, params["q"])
    selected = params["matches"]
    for j in range(32):
        field, idx = divmod(selected[j], 8)
        a = data[:, 8 * field : 8 * field + 8] @ probe.directions()[:, idx]
        b = data[:, v.N :] @ params["q"][:, j]
        cosine = a @ b / np.linalg.norm(a) / np.linalg.norm(b)
        assert cosine == pytest.approx(corr[selected[j], j])
        assert cosine == pytest.approx(np.max(np.abs(corr[:, j])))


def test_value_reconstruction_distinguishes_levels_and_differences():
    rng = np.random.default_rng(5)
    z = rng.normal(size=(8, hd.PATCHES, 3))
    w = rng.random(size=(8, hd.PATCHES))
    w /= w.sum(0)
    c = rng.normal(size=(3, 32))
    for level in (False, True):
        ref = replay.weighted(w, replay.contrasts(z @ c, level))
        got = replay.weighted(w, replay.contrasts(z, level)) @ c
        np.testing.assert_allclose(got, ref, atol=1e-12)
        if level:
            repeated = z.reshape(8, *hd.GRID, -1).mean(2, keepdims=True)
            means = np.broadcast_to(repeated, (8, *hd.GRID, 3)).reshape(z.shape)
            np.testing.assert_allclose(replay.contrasts(z, True) + means, z, atol=1e-12)
        else:
            np.testing.assert_allclose(got, (replay.weighted(w, z) - z[0]) @ c, atol=1e-12)


def test_path_product_rule_and_mode_support():
    rng = np.random.default_rng(729)
    terms = rng.normal(size=(5, 8, 7, 32))
    x = terms.sum(0)
    w = rng.random(size=(8, 7))
    w /= w.sum(0)
    inv = rng.uniform(0.25, 3, size=(8, 7))
    parts = spatial.decompose(w, terms, inv, x)
    value = x * inv[..., None]
    np.testing.assert_allclose(parts.sum(0), replay.weighted(w, value) - value[0], atol=1e-12)
    for i, name in enumerate(("mean", "one", "two", "high")):
        wave = np.cos(2 * np.pi * i * np.arange(12) / 12)
        field = np.broadcast_to(wave[None, :, None, None], (*hd.GRID, 32)).reshape(-1, 32)
        actual = spatial.bands(field)
        np.testing.assert_allclose(actual[name], field, atol=1e-12)
        for k, b in actual.items():
            if k != name:
                np.testing.assert_allclose(b, 0, atol=1e-12)


def test_spectral_map_equals_circular_design_in_real_space():
    rng = np.random.default_rng(815)
    x = rng.normal(size=(hd.PATCHES, ring.W + 4))
    ids = ring.INPUTS["pair"]
    parts = x[:, ids].reshape(*hd.GRID, -1)
    expanded = np.concatenate([np.roll(parts, lag, axis=1) for lag in range(12)], axis=-1).reshape(
        hd.PATCHES, -1
    )
    y = expanded @ rng.normal(size=(expanded.shape[1], 32))
    g = ring.gram(x, y)
    direct = np.c_[x, y]
    np.testing.assert_allclose(ring.real_cov(g), direct.T @ direct, atol=1e-8)
    _, coeff = ring.operator(g, ids, False)
    z = np.c_[expanded, y]
    b = kn.ridge(z.T @ z, np.arange(expanded.shape[1]), np.arange(expanded.shape[1], z.shape[1]))
    np.testing.assert_allclose(ring.apply(x[:, ids], coeff), expanded @ b, atol=1e-10)
    y = np.cos(2 * np.pi * np.arange(12) / 12)
    q = np.stack((y, np.roll(y, 3)), axis=-1)
    z = ring.phase(np.broadcast_to(q[None, :, None, :], (*hd.GRID, 2)).reshape(-1, 2))
    assert z[1, 3] / np.sqrt(z[1, 0] * z[1, 1]) == pytest.approx(-1)


def test_value_tables():
    p = Path(__file__).resolve().parents[1] / "results/E10/c8/values"
    info = json.loads((p / "summary.json").read_bytes())
    assert info["checkpoint"] == c8.CHECKPOINT and info["head"] == "B2.H11"
    assert info["max_direct_rms"] < 5e-5 and info["max_spatial_direct_rms"] < 5e-5
    assert info["max_spatial_relative_error"] < 1e-4
    assert set(info["validation_origins"]).isdisjoint(info["spatial_origins"])

    def rows(name):
        with (p / (name + ".csv")).open() as f:
            return list(csv.DictReader(f))

    pcs = rows("principal")
    assert len(pcs) == 64 and all(float(x["pilot_correlation"]) > 0 for x in pcs)
    for t in (31, 63):
        assert float(pcs[t]["cumulative"]) == pytest.approx(1)
    assert len(rows("paths")) == len(spatial.PATHS)
    assert len(rows("phase")) == 12
    assert tuple(r["candidate"] for r in rows("ring")) == ring.RULES
    assert len(rows("interventions")) == len(v.INTERVENTIONS) * 10
    assert len(rows("substitutions")) == 2 * len(replay.CANDIDATES) + len(spatial.RULES)
