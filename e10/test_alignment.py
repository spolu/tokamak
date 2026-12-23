"""Synthetic and aggregate-only tests of E10 phase and flux diagnostics."""

import csv
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from e9.dataset import ORIGINS, TRAIN
from e9.faft import measured

from .align_age import match
from .align_check import repeated
from .align_predict import VIEWS, factor, features, view
from .align_xl import modes, quantities, rotate
from .alignment import CASES, block, periodic, product_shares, spectrum
from .test_xl import fixture

HERE = Path(__file__).resolve().parents[1] / "results/E10/alignment"


def test_parseval_amplitude_and_angles():
    rng = np.random.default_rng(952)
    a, b, p = rng.normal(size=(3, 80, 24))
    w = np.linspace(0.8, 1.3, 24)
    w /= w.sum()
    n = (8 + a) * 1e18
    v = b * 1000
    d = spectrum(n, v, p, w)
    other = repeated(n, v, w)
    np.testing.assert_allclose(d["c"].sum(-1), d["rho"], atol=2e-15)
    np.testing.assert_allclose(d["S"] * d["alignment"], d["rho"], atol=2e-15)
    np.testing.assert_allclose(d["c"][:, 0] * d["H"], other["low_G"], atol=2e-14)
    np.testing.assert_allclose(d["G"], other["G"], atol=2e-14)
    for i in [0, 4, 8]:
        np.testing.assert_allclose(d["spectra"][:, i : i + 4].sum(-1), 1)
    np.testing.assert_allclose(d["spectra"][:, 12:].sum(-1), d["S"])
    np.testing.assert_allclose(sum(product_shares(a, b)), 1)
    xn = 2 * np.pi * np.arange(24) / 24
    for k, i in [(1, 0), (2, 0), (4, 1), (8, 2)]:
        x = np.cos(k * xn)[None]
        u = spectrum(x, x, np.sin(k * xn)[None], np.ones(24) / 24)
        assert u["c"][0, i] == pytest.approx(1)
        assert u["voltage_q"][0, i] == pytest.approx(-1)


def test_signed_periodic_difference_and_joint_windows():
    _, geo, _ = fixture()
    for name in ("jacobgeo", "bmag"):
        geo[name][:] = 1
    r = np.arange(24) * 2 * np.pi / 24
    phi = np.broadcast_to(-np.sin(2 * r), (200, 24))
    n = (2 + np.cos(2 * r) + np.arange(200)[:, None]) * 1e20
    w = np.full(24, 1 / 24)
    per = periodic(n, phi, w, geo)
    expected = 0.5 * np.sin(4 * np.pi / 24) / np.diff(geo["y"])[0]
    np.testing.assert_allclose(per["periodic_bands"][:, 0], expected)
    v = np.cos(2 * r)[None] + np.arange(200)[:, None]
    truth = block(n, v, w, ORIGINS, 10)
    np.testing.assert_allclose(factor(truth), truth[:, 3])
    assert truth[0, 3] == pytest.approx(8.25 + 0.5)
    assert truth[0, 2] == pytest.approx(1.0)
    with pytest.raises(ValueError):
        block(n, v, w, np.array([199]), 1)
    with pytest.raises(ValueError):
        block(n, v, w, np.array([1]), 4, future=False)


def test_fourier_phase_tangent_and_native_readout():
    rng = np.random.default_rng(4)
    raw, geo, scale = fixture()
    raw[8] += rng.normal(size=raw[8].shape)
    x = torch.tensor(raw / scale.std[:, None, None, None], requires_grad=True)
    d = quantities(x, scale, geo)
    assert d[2].item() == pytest.approx(measured(raw[None], geo), rel=1e-10)
    assert (d[0] * d[1]).item() == pytest.approx(d[2].item())
    grad = torch.autograd.grad(d[0], x)[0]
    z = modes(grad.numpy()[:, 12], x.detach().numpy()[:, 12])
    np.testing.assert_allclose(z[0] + z[1], z[2], atol=1e-14)
    batch = x.detach()[None, None].repeat(1, 4, 1, 1, 1, 1)
    for k in (1, 3, 7, 11):
        plus, minus = [rotate(batch, eps, k) for eps in (1e-5, -1e-5)]
        torch.testing.assert_close(plus[:, :3], batch[:, :3])
        fd = (quantities(plus[0, -1], scale, geo) - quantities(minus[0, -1], scale, geo)) / 2e-5
        assert fd[0].item() == pytest.approx(z[0, 1, k - 1], abs=2e-9)


def test_future_values_and_labels_cannot_enter_alignment_features():
    rng = np.random.default_rng(23)
    d = {
        k: rng.normal(size=(len(CASES), 200, width))
        for k, width in [
            ("local", 10),
            ("grad", 4),
            ("gaps", 4),
            ("shear", 3),
            ("spectra", 16),
            ("c", 4),
            ("q", 3),
            ("voltage_c", 4),
            ("voltage_q", 3),
        ]
    }
    for name in ("H", "G", "rho"):
        d[name] = rng.normal(size=(len(CASES), 200))
    a = features(d)
    for value in d.values():
        value[TRAIN:, 100:] *= -10
    d["target"] = rng.normal(size=4)
    b = features(d)
    for name in VIEWS:
        x, y = [view(*panel, name) for panel in (a, b)]
        np.testing.assert_array_equal(x[:TRAIN], y[:TRAIN])
        np.testing.assert_array_equal(x[:, :51], y[:, :51])
    delayed = d["q"][:24, ORIGINS[:, None] + np.arange(-43, -39)]
    training = delayed[:TRAIN]
    standardized = (delayed - training.mean((0, 1, 2))) / training.std((0, 1, 2))
    np.testing.assert_allclose(a[1][:, :51], standardized[:, :51])
    assert np.count_nonzero(view(*a, "Phase") != view(*a, "OldQ")) == 24 * 126 * 4 * 3


def test_common_clock_rejects_gaps_or_missing_overlap():
    t = 2 * np.arange(200, dtype=float)
    i, j = match(np.stack([t, t + 280.02]))
    assert len(i) == len(j) == 60 and i[0] == 140 and j[-1] == 59
    for other in (t + 282, t + 0.1, t[::-1]):
        with pytest.raises(ValueError):
            match(np.stack([t, other]))


def table(name):
    with (HERE / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


def test_signed_bands_and_age_controls():
    obs = table("accounting")
    assert len(obs) == 48 and [r["run"] for r in obs] == [c.sid for c in CASES]
    for r in obs:
        for keys in [("H", "rho"), ("S", "alignment"), ("low", "mid", "high", "ends")]:
            assert sum(float(r[k + "_share"]) for k in keys) == pytest.approx(1)
        assert sum(float(r[k + "_rho"]) for k in ("low", "mid", "high", "ends")) == pytest.approx(
            float(r["rho"])
        )
    full = [r for r in table("bands") if r["period"] == "full"]
    assert len(full) == 24 and sum(float(r["G"]) < 0 for r in full) == 24
    assert sum(float(r["low_rho"]) < 0 for r in full) == 23
    assert sum(float(r["low_G"]) for r in full) / sum(float(r["G"]) for r in full) == pytest.approx(
        0.970, abs=0.001
    )
    for r in table("bands") + table("warm-bands"):
        assert float(r["low_G"]) + float(r["rest_G"]) == pytest.approx(float(r["G"]), abs=2e-8)
        assert sum(
            float(r[k]) for k in ("via_low_size", "via_low_cos", "cov_low")
        ) == pytest.approx(float(r["low_G"]), abs=2e-8)
    age = [r for r in table("matched-age") if r["period"] == "overlap"]
    assert len(age) == 24 and sum(float(r["G"]) < 0 for r in age) == 19
    assert max(float(r["max_clock_difference_us"]) for r in age) < 0.05


def test_score_and_intervention_public_support():
    for name, count in [("validation", 16), ("validation_short", 16), ("other_train", 24)]:
        scores = table(name + "-scores")
        runs = table(name + "-runs")
        assert all(int(r["runs"]) == count for r in scores)
        groups = {}

        def signature(r):
            return tuple(r[k] for k in ("method", "view", "path", "lead_us", "target"))

        for r in runs:
            groups.setdefault(signature(r), []).append(float(r["mse"]))
        for r in scores:
            if r["target"] in ("G", "rho"):
                group = groups[signature(r)]
                assert len(group) == count
                assert np.sqrt(np.mean(group)) == pytest.approx(float(r["rmse"]), rel=1e-7)
    atlas = json.loads((HERE / "atlas.json").read_bytes())
    assert atlas["selected_one_based"] == [2, 9]
    for group in ("pilot", "validation"):
        r = atlas[group]
        for k, pos in [("heads", (1, 8)), ("maps", (0, 0))]:
            for field in ("rho", "H"):
                a = np.array(r[k][field]["rms_grid"]) ** 2
                assert np.unravel_index(a.argmax(), a.shape) == pos
                assert a[pos] / a.sum() == pytest.approx(r[k][field]["fraction"])
        assert r["histories"] == (32 if group == "pilot" else 64)
    assert np.max(list(atlas["validation"]["edits"]["relative_fd"].values())) < 0.001
