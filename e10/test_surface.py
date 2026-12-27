"""Synthetic physics and public regression checks. No retrieval or private inputs."""

from functools import partial
from itertools import permutations
from pathlib import Path

import numpy as np
import pytest

from e0.physics import EV, MASS

from .surface import FACTOR, RADII, attribution, channels, drift, modal, parallel, translate
from .surface_check import area, load_csv, outside
from .surface_summary import main, vector

HERE = Path(__file__).resolve().parents[1] / "results/E10/surface"


def selected(name, **kwargs):
    return [
        r
        for r in load_csv(HERE / (name + ".csv"))
        if all(r[k] == str(v) for k, v in kwargs.items())
    ]


def test_parseval_amplitudes_and_signed_phase():
    y = np.arange(24) * np.pi / 12
    size = np.array([1.0, 2.0, 3.0])[:, None]
    n = 11 + size * 2 * np.cos(y) + 3 * np.sin(2 * y)
    v = 7 + 4 * np.cos(y + np.pi / 3) - np.sin(2 * y)
    v = np.broadcast_to(v, n.shape)
    levels, f = modal(n, v, audit=True)
    np.testing.assert_allclose(
        [levels[k] for k in ("G", "k1", "k2", "low", "mid")], [2.5, 4.0, -1.5, 2.5, 0.0], atol=1e-12
    )
    np.testing.assert_allclose(f[:, 3], [0.5, -1])
    np.testing.assert_allclose(f[:, 2], [size.mean() / np.sqrt((size**2).mean()), 1])
    w = np.linspace(1.0, 2.0, 24)
    w /= w.sum()
    lev, _ = modal(n, v, w)
    expected = np.mean([np.cov(p, q, aweights=w, ddof=0)[0, 1] for p, q in zip(n, v, strict=True)])
    assert lev["G"] == pytest.approx(expected)
    with pytest.raises(ValueError, match="Undefined"):
        modal(np.zeros_like(n), v)


def test_attribution_permutations_and_sign():
    rng = np.random.default_rng(16)
    nt, pt = rng.standard_normal((2, 3, 2, 4))
    w, z = rng.random((2, 3))
    base, order = attribution(nt, pt, w, z)
    reverse = attribution(pt, nt, z, w)
    np.testing.assert_allclose(reverse, -np.array([base, order]), atol=1e-12)
    a, b = [
        np.concatenate((x, np.broadcast_to(u[:, None, None], (3, 2, 1))), axis=2)
        for x, u in ((nt, w), (pt, z))
    ]
    brute = np.zeros_like(order)
    for perm in permutations(range(5)):
        start = b.copy()
        for k in perm:
            before = start.prod(-1)
            start[..., k] = a[..., k]
            brute[..., k] += start.prod(-1) - before
    np.testing.assert_allclose(order, brute / 120, atol=1e-12)
    np.testing.assert_allclose(base.sum(-1), order.sum(-1), atol=1e-12)


def test_real_fractional_seam_and_open_ends():
    y = 2 * np.pi * np.arange(24) / 24
    x = np.cos(y) + np.cos(12 * y)
    np.testing.assert_allclose(
        translate(x, 0.1), np.cos(y + 0.2 * np.pi) + np.cos(12 * (y + 0.2 * np.pi)), atol=1e-13
    )
    g = {
        "dz": 1.0,
        "dy": 2 * np.pi / 24,
        "closed": np.array([True, False]),
        "q": np.array([2.6, 2.6]),
        "by": 1.0,
        "bz": 2.0,
        "b": np.ones((2, 16, 1)),
        "j": 0.5,
    }
    phi = np.zeros((1, 2, 16, 24))
    phi[:, :, -1] = np.sin(y)
    phi[:, :, 0] = np.cos(y)
    d = parallel(phi, g, "deck")
    np.testing.assert_allclose(d[0, 0, 0], -0.5 * np.sin(y + 3 * np.pi * 2.6), atol=1e-13)
    np.testing.assert_allclose(d[0, 0, -1], 0.5 * np.cos(y - 3 * np.pi * 2.6), atol=1e-13)
    np.testing.assert_allclose(d[0, 1, 0], -np.cos(y), atol=1e-13)
    np.testing.assert_allclose(d[0, 1, -1], np.sin(y), atol=1e-13)
    v, gb = drift(phi, g, "y_only")
    np.testing.assert_allclose(v[0, 0, 0], 4 * np.sin(y) * np.sinc(1 / 12), atol=1e-13)
    np.testing.assert_array_equal(gb, 0)


def test_pressure_drift_does_not_divide_by_density():
    m = np.zeros((1, 9, 2, 3, 24))
    m[:, 1] = -1e20
    m[:, 7] = 2 * EV * 1e20 / MASS["ion"]
    m[:, 6] = 2 * EV * 1e20 / MASS["elc"]
    with np.errstate(divide="raise", invalid="raise"):
        q = channels(m, np.ones_like(m[:, 1]), np.full((2, 3, 1), 2.0))
    np.testing.assert_allclose(q["Ni"]["gradB"], 2.0)
    np.testing.assert_allclose(q["Ni"]["total"], 1.0)
    np.testing.assert_allclose(q["Ne"]["total"], -2.0)
    np.testing.assert_allclose(q["Ki"]["total"], EV * 1e20 / 1e3)
    assert "Fi" not in q


def test_poloidal_measure_and_partitions():
    m, q = area(1.7, -0.6, np.array([0.04]))
    assert q.item() == pytest.approx(2.6)
    assert 13 < m.item() < 14
    z = np.linspace(-np.pi, np.pi, 17)
    assert outside(0, z).sum() == pytest.approx(8)
    assert outside(0.6, z).sum() < 8 < outside(-0.6, z).sum()
    assert outside(0.6, z).sum() + outside(-0.6, z).sum() == pytest.approx(16)


def test_sums_and_angular_reconstruction():
    for name in ("surface", "angles", "local", "local-radii"):
        rows = selected(name)
        q = partial(vector, rows)
        np.testing.assert_allclose(q("low"), q("k1") + q("k2"), atol=1e-6)
        np.testing.assert_allclose(q("low"), sum(q(k) for k in FACTOR), atol=1e-6)
        np.testing.assert_allclose(
            q("G"), sum(q(k) for k in ("low", "mid", "high", "ends")), atol=1e-6
        )
        if name != "angles":
            np.testing.assert_allclose(q("low"), sum(q("order_" + k) for k in FACTOR), atol=1e-6)
    angles = selected("angles")
    assert len(angles) == 12 * 4 * 16
    for r in selected("surface", window="overlap"):
        block = [p for p in angles if (p["x"], p["nt"]) == (r["x"], r["nt"])]
        assert sorted(int(b["z"]) for b in block) == list(range(16))
        for key in ("G", "low", "mid", "M_nt", "M_pt", *FACTOR):
            assert sum(vector(block, key)) == pytest.approx(float(r[key]), abs=1e-6)


def test_independent_sweep_and_crossover():
    primary = {(r["nt"], r["x"], r["window"]): r for r in selected("surface")}
    sweep = selected("radial")
    assert len(sweep) == 34 * 12 * 4
    for k in ("G", "low", "mid", "rest"):
        np.testing.assert_allclose(
            vector(sweep, k + "_delta"),
            sum(vector(sweep, k + "_" + suffix) for suffix in ("geom", "fields", "parallel")),
            atol=2e-6,
        )
    for r in sweep:
        if int(r["x"]) not in RADII:
            continue
        old = primary[r["nt"], r["x"], r["window"]]
        for k in ("G", "low", "mid"):
            for f in ("nt", "pt", "delta"):
                assert float(old[k if f == "delta" else k + "_" + f]) == pytest.approx(
                    float(r[k + "_" + f]), abs=1e-6
                )
    for w in ("overlap", "terminal"):
        for x in range(1, 35):
            block = [r for r in sweep if int(r["x"]) == x and r["window"] == w]
            assert len(block) == 12
            assert bool(vector(block, "low_delta").mean() > vector(block, "mid_delta").mean()) == (
                x >= 12
            )


def test_failed_thermal_check_is_retained():
    rows = selected("leverage", x=12, term="Fi")
    assert len(rows) == 8
    peak = max(rows, key=lambda r: abs(float(r["largest"])))
    assert int(peak["largest_flagged"]) == 1 and float(peak["largest"]) > 17000
    assert float(peak["total"]) == pytest.approx(
        float(selected("energy", channel="Fi", x=12, window="overlap", run=peak["run"])[0]["total"])
    )


def test_aggregate_rebuild_and_counts(tmp_path):
    main(HERE, tmp_path)
    for key in ("summary.csv", "fractions.csv", "transport.csv"):
        assert (HERE / key).read_bytes() == (tmp_path / key).read_bytes()
    for x in (11, 12):
        (row,) = selected("summary", x=x, panel="surface", by="all", window="overlap")
        assert [int(row[k]) for k in ("pairs", "G_positive", "low_positive")] == [12, 11, 10]
    for panel, window, count in [
        ("surface", "overlap", 10),
        ("new", "common", 83),
        ("original", "common", 20),
    ]:
        (row,) = selected("fractions", panel=panel, by="all", window=window)
        assert int(row["larger_rise_NT"]) == count
        assert row["pairs"] == row["NT_up"] == row["PT_up"]
