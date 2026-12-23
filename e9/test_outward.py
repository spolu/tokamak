"""Synthetic support, alignment and leakage checks for the outward E9 probe."""

import csv
from pathlib import Path

import numpy as np
import pytest

from . import paired
from .dataset import ORIGINS, ROSTER, TRAIN
from .outward import VIEWS, prepare, view


def observations(rng):
    z = rng.uniform(1, 4, (len(ROSTER), 200, 11))
    z[..., 5] *= 1e17
    z[..., 9] *= 1e3
    z[..., 10] = z[..., 5] * z[..., 9] / 1e20 * rng.uniform(-1, 1, z.shape[:2])
    return z


def test_exact_leads_current_and_stale_sources():
    rng = np.random.default_rng(815)
    outer, sep = observations(rng), observations(rng)
    a, f, s, y, ctrl = prepare(16, ROSTER, sep, outer)
    np.testing.assert_array_equal(y[..., 0], outer[:, ORIGINS + 6, 5])
    np.testing.assert_array_equal(y[..., 1], outer[:, ORIGINS + 7, 9])
    np.testing.assert_array_equal(ctrl["persist"][..., 0], outer[:, ORIGINS, 5])
    np.testing.assert_allclose(ctrl["mean100"][:, 0, 1], outer[:, :50, 9].mean(1))
    assert np.array_equal(view(a, f, s, "B")[..., :-1], view(a, f, s, "C")[..., :-1])
    np.testing.assert_array_equal(view(a, f, s, "C")[..., -1], f[..., 6])
    np.testing.assert_array_equal(view(a, f, s, "Rho")[..., -1], f[..., 8])
    np.testing.assert_array_equal(view(a, f, s, "D")[..., -1], s[..., 6])
    np.testing.assert_array_equal(view(a, f, s, "OldG")[..., -1], s[..., 6])
    np.testing.assert_array_equal(view(a, f, s, "OldG")[..., :-1], view(a, f, s, "B")[..., :-1])
    np.testing.assert_allclose(
        s[..., 6], paired.standard(sep[:, ORIGINS[:, None] + np.arange(-43, -39), 10, None])[..., 0]
    )
    for delay in (-1, 47):
        with pytest.raises(ValueError):
            paired.history(sep, delay=delay)


def test_fits_cannot_see_validation_or_future():
    rng = np.random.default_rng(77)
    outer, sep = observations(rng), observations(rng)
    left = prepare(26, ROSTER, sep, outer)
    outer[TRAIN:, 100:] *= 2
    sep[TRAIN:, 100:] *= 3
    right = prepare(26, ROSTER, sep, outer)
    for name in VIEWS:
        x, x2 = [view(*args[:3], name) for args in (left, right)]
        np.testing.assert_array_equal(x[:TRAIN], x2[:TRAIN])
        np.testing.assert_array_equal(x[:, :51], x2[:, :51])
    assert np.any(left[3][TRAIN:, 50] != right[3][TRAIN:, 50])
    for args, x0 in [(left, x), (right, x2)]:
        p = dict(paired.fit(x0, args[3], 112, lambda: None, seeds=()))["ridge"]
        if args is left:
            base = p.copy()
        else:
            np.testing.assert_allclose(p[:, :, :51], base[:, :, :51])


def test_ridge_fixed_penalty_and_roc_ties():
    rng = np.random.default_rng(911)
    x = rng.normal(size=(30, 7))
    y = rng.normal(size=(17, 2))
    z = (x - x[:17].mean(0)) / x[:17].std(0)
    expected = y.mean(0) + z @ np.linalg.solve(
        z[:17].T @ z[:17] + 17 * 0.05 * 5 * np.eye(7), z[:17].T @ (y - y.mean(0))
    )
    np.testing.assert_allclose(paired.ridge(x, y, 5), expected, atol=1e-12)
    labels = np.array([[0.0] * 20 + [1.0, 1.0]])
    p = labels[None].copy()
    p[0, 0, 0] = 1
    assert paired.roc(labels, p, 0.5) == 1
    p[0, 0, 1] = 1
    assert paired.roc(labels, p, 0.5) == 0
    assert paired.roc(labels, p, 2) is None


def test_published_outward_pairing():
    path = Path(__file__).resolve().parents[1] / "results/E9/outward"

    def read(name):
        with (path / (name + ".csv")).open() as f:
            return list(csv.DictReader(f))

    for panel, runs, tasks in [("validation", 16, 6), ("other_train", 24, 2)]:
        scores = read(panel + "-scores")
        samples = read(panel + "-runs")
        changes = read(panel + "-contrasts")
        assert len(samples) == len(scores) * runs == 15 * runs * tasks
        assert len(changes) == 14 * tasks

        def select(row):
            return (row["cell"], row["field"], row["lead_us"], row["model"])

        grouped = {}
        for r in samples:
            group = grouped.setdefault((*select(r), r["view"]), {})
            assert r["run"] not in group
            group[r["run"]] = [float(r[k]) for k in ("mse", "centered_mse")]
        err = {k: np.array([v[i] for i in sorted(v)]) for k, v in grouped.items()}
        for r in scores:
            z = err[(*select(r), r["view"])]
            assert len(z) == runs
            assert np.sqrt(z[:, 0].mean()) == pytest.approx(float(r["rmse"]), rel=1e-7)
        for r in changes:
            a, b = [err[(*select(r), r[k])] for k in ("base", "added")]
            np.testing.assert_allclose(
                1 - b.mean(0) / a.mean(0),
                [float(r[k]) for k in ("gain", "gain_centered")],
                atol=2e-8,
            )
            assert int(r["wins"]) == sum(b[:, 0] < a[:, 0])
        frozen = [q for q in read("sweep") if q["fixed"] == "True" and q["panel"] == panel]
        assert len(frozen) == tasks
        for r in frozen:
            for a, b in [("A", "B"), ("B", "C")]:
                ref = next(
                    q
                    for q in changes
                    if select(q) == (*select({**r, "model": "ridge"}),)
                    and q["base"] == a
                    and q["added"] == b
                )
                assert float(ref["gain"]) == pytest.approx(float(r[b + "_vs_" + a]), abs=1e-8)
