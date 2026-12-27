"""E10-SEP: real-space, signed-scale and native P1 checks on synthetic and public inputs."""

from itertools import product

import numpy as np
import pytest

from e0.physics import CORNERS

from . import sep, sep_parity, sep_report
from .sep_trace import basis, cartesian, face, fluctuation, project, projection, q
from .surface import translate
from .surface_check import load_csv


def test_cardinal_translation_and_signed_filter():
    rng = np.random.default_rng(116)
    a = rng.normal(size=(5, 6, 24))
    p = rng.random(size=6)
    w = sep.interpolate(p)
    np.testing.assert_allclose(np.moveaxis(a, 0, 1) @ w, translate(a, p).swapaxes(0, 1), atol=1e-13)
    # Symmetric shift reverses a 40 mm wave, nulls 80 mm, preserves some of 160 mm.
    weight = sep.lag_weight(np.asarray(0.16))
    np.testing.assert_allclose(weight[[0, 1, 3]], [2**-0.5, 0, -1], atol=1e-14)
    smooth = sep.smooth(0.16, 80)
    assert smooth[1] == 0 and np.all(np.diff(smooth) < 0)


def test_lag_and_real_space_including_nyquist():
    rng = np.random.default_rng(21)
    n, v = rng.normal(size=(2, 10, 4, 8, 24))
    length = rng.uniform(0.1, 0.4, (4, 8))
    measure = rng.uniform(0.5, 1.5, (4, 8))
    w = sep.interpolate(0.02 / length)
    kernel = (w + w.swapaxes(-1, -2)) / 2
    x, y = [np.fft.rfft(a, norm="forward")[..., 1:] for a in (n, v)]
    rates = (x.conj() * y).real.mean(0) * measure[..., None]
    rates[..., :-1] *= 2
    assert sep.real_check(n, v, measure, kernel, length, rates) < 1e-12
    with pytest.raises(ValueError, match="covariance"):
        sep.real_check(n, v, measure, kernel, length, rates * 0.85)


def test_connection_sign_and_no_artificial_seam():
    rng = np.random.default_rng(27)
    a = rng.normal(size=(10, 5, 16, 24))
    periods = np.arange(5) * 0.121 + 0.05
    # Remove Nyquist, whose sine is unobservable on the grid.
    a[..., -1, :] = translate(a[..., -1, :], 0.5 / 24)
    a[..., 0, :] = translate(a[..., -1, :], periods)
    corr = sep.connection(a, periods / 1.5)
    np.testing.assert_allclose(corr[:, 0], 1)
    assert np.all(corr[:, 1:] < 0.99)
    with pytest.raises(ValueError, match="Undefined"):
        sep.connection(np.zeros_like(a), periods)


def test_geometric_identification_and_deck():
    x = np.arange(37) / 300
    y = np.linspace(-sep.LY / 2, sep.LY / 2, 25)
    z = np.linspace(-np.pi, np.pi, 17)
    m, turn = cartesian(1.7, -0.6, x, y, z)
    alt, actual = cartesian(1.7, -0.6, x, y, z, deck=True)
    np.testing.assert_allclose(m, alt, atol=1e-7)
    np.testing.assert_allclose(actual, turn, atol=1e-7)
    np.testing.assert_allclose(turn, 3 * q(x))
    np.testing.assert_allclose(turn[12], 7.8)
    np.testing.assert_allclose(np.exp(2j * np.pi * (3 * q(x) - turn)), 1, atol=1e-13)
    assert not np.isclose(np.exp(1j * np.pi * turn[12]), 1)


def test_p1_face_values_and_fluctuations():
    rng = np.random.default_rng(32)
    a = rng.normal(size=(4, 3, 24, 8))
    points = np.array(list(product([0.0, 1.0], repeat=2)))
    for i, sign in enumerate([-1, 1]):
        t = face(a, sign)
        corners = t @ basis(*points.T).T
        np.testing.assert_allclose(corners, (a @ CORNERS)[..., i::2], atol=3e-15)
        u = fluctuation(t)
        np.testing.assert_allclose(u[..., :2].mean(-2), 0, atol=2e-15)
        np.testing.assert_array_equal(u[..., 2:], t[..., 2:])


def test_integer_shift_and_sheared_adjoint():
    rng = np.random.default_rng(4)
    a, b = rng.normal(size=(2, 3, 4, 24, 4))
    np.testing.assert_allclose(project(a, np.full(5, 3 / 24)), np.roll(a, -3, axis=2), atol=1e-13)
    shift = np.array([3.12, 3.25, 3.27, 3.2, 3.54])
    out = project(a, shift)
    # Projection preserves both y-integrated modes. Its adjoint is the reverse translation.
    np.testing.assert_allclose(out[..., :2].sum(-2), a[..., :2].sum(-2), atol=1e-12)
    np.testing.assert_allclose((b * out).sum(), (project(b, -shift) * a).sum(), atol=1e-11)
    assert np.linalg.norm(out) < np.linalg.norm(a)
    with pytest.raises(ValueError, match="quadrature"):
        projection(0.0, 1.5, order=2)


def test_proposed_phase_offset_on_projected_harmonics():
    shifts = 1.5 * q(np.arange(13) / 300)
    # This tests the independent projection, not a solver execution.
    y = (np.arange(24) + 0.5) / 24
    for k in (3, 4, 5):
        a = np.zeros((2, 12, 24, 4))
        a[..., 0] = np.cos(2 * np.pi * k * y)
        a[..., 2] = np.sin(2 * np.pi * k * y)
        b = project(a, shifts)
        np.testing.assert_allclose(project(a, shifts + 0.5), (-1) ** k * b, atol=1e-12)


def test_trace_evidence():
    faces = load_csv(sep.HERE / "faces.csv")
    assert len(faces) == 7 * 3 * 38 * 2
    for row in faces:
        if (
            row["view"] == "fluctuation"
            and row["epoch"] != "initial"
            and row["region"] in ("closed", "open")
        ):
            passed = row["region"] == "closed" and row["shift"] in ("deck", "callback")
            assert int(row["passes"]) == (int(row["frames"]) if passed else 0)
    maps = load_csv(sep.HERE / "geometry.csv")
    assert len(maps) == 60 and max(float(r["deck_max_m"]) for r in maps) < 1e-7
    links = load_csv(sep.HERE / "connections.csv")
    for row in links:
        if row["region"] == "closed":
            assert row["deck_first"] == row["runs"]


def test_scale_scores_and_public_rebuild(tmp_path):
    sep_report.main(sep.HERE, tmp_path)
    for k in ("scores", "groups", "profiles"):
        assert (tmp_path / (k + ".csv")).read_bytes() == (sep.HERE / (k + ".csv")).read_bytes()
    scores = load_csv(tmp_path / "scores.csv")
    for group, expected in zip(
        sep_report.PANELS, [(102, 108, 109, 100), (93, 97, 98, 91)], strict=True
    ):
        for name, count in zip(("D", "lag", "smooth", "interior"), expected, strict=True):
            rows = {r["window"]: r for r in scores if r["stat"] == name and r["group"] == group}
            assert int(rows["common"]["both_signs"]) == count
            assert set(rows) == set(sep.WINDOWS)
            assert all(int(r["broad"]) and int(r["bracket"]) for r in rows.values())
    sweep = load_csv(sep.HERE / "sweep.csv")
    assert len(sweep) == 2 * len(sep.WINDOWS) * 61
    for key, lo, hi in (("broad", 62, 142), ("bracket", 66, 124), ("exact", 78, 94)):
        passed = {
            i
            for i in range(40, 161, 2)
            if all(int(r[key]) for r in sweep if r["group"] == "pooled116" and int(r["mm"]) == i)
        }
        assert passed == set(range(lo, hi + 1, 2))


def test_coherence_and_parity_predictions():
    a = np.broadcast_to(np.array([1j, 2.0, -3j]), (5, 6, 12, 3)).copy()
    np.testing.assert_allclose(sep_parity.fraction(a), 1)
    a[:, :, ::2] *= -1
    np.testing.assert_allclose(sep_parity.fraction(a), 0)
    with pytest.raises(ValueError, match="power"):
        sep_parity.fraction(a * 0)
    with pytest.raises(ValueError, match="surfaces"):
        sep_parity.nodes(2, (1, 11))
    for k in (3, 4, 5):
        for region in sep_parity.SECTIONS.values():
            m, x = sep_parity.nodes(k, region)
            y = np.arange(34, dtype=float) * 3 + 7
            np.testing.assert_allclose(sep_parity.contrasts(y, k, region), 0, atol=1e-12)
            y[x - 1] += (-1.0) ** m
            np.testing.assert_allclose(sep_parity.contrasts(y, k, region), 2, atol=1e-12)


def test_published_parity_and_each_simulation():
    rows = load_csv(sep.HERE / "parity-pairs.csv")
    scores = load_csv(sep.HERE / "parity.csv")
    assert len(rows) == 1044 and len(scores) == 576
    for field in sep_parity.OBSERVABLES:
        for period in sep.WINDOWS[:3]:

            def match(r, field=field, period=period):
                return r["window"] == period and r["field"] == field

            data = [r for r in rows if match(r)]
            assert len(data) == 116
            base = [
                r
                for r in scores
                if match(r)
                and r["group"] == "pooled116"
                and r["test"] == "primary"
                and r["k"] == "mean"
            ]
            for side in ("nt", "pt"):
                a, b = [
                    np.array(
                        [[float(r[f"{part}_{side}_{k}"]) for k in (3, 4, 5)] for r in data]
                    ).mean(1)
                    for part in ("closed", "open")
                ]
                assert (a > 0).all() and (a > b).all()
                if period == "common":
                    assert np.min(a) > np.max(b)
                (published,) = [r for r in base if r["arm"] == side]
                np.testing.assert_allclose(
                    [a.mean(), b.mean()],
                    [float(published[k]) for k in ("closed", "open")],
                    atol=1e-8,
                )
                assert int(published["both"]) == 116
            if field == "rate":
                (delta,) = [r for r in base if r["arm"] == "delta"]
                assert int(delta["both"]) == {"common": 80, "early": 73, "late": 75}[period]


def test_positions_and_nodes_reproduce_parity_scores():
    rows = load_csv(sep.HERE / "parity-radii.csv")
    scores = load_csv(sep.HERE / "parity.csv")
    assert len(rows) == 816
    for score in scores:
        if score["window"] != "common" or score["k"] != "mean":
            continue

        def selected(r, score=score):
            return all(r[k] == score[k] for k in ("group", "arm", "field"))

        block = [r for r in rows if selected(r)]
        assert [int(r["x"]) for r in block] == list(range(1, 35))
        data = np.array([[float(r[f"k{k}"]) for k in (3, 4, 5)] for r in block])
        for region, interval in sep_parity.SECTIONS.items():
            skip = region == "closed" and score["test"] == "without_x1"
            value = sep_parity.diagnostic(data, interval, skip_inner=skip)[-1]
            np.testing.assert_allclose(value, float(score[region]), atol=1e-7)
