"""Native X0 algebra, curvature limits, conservation and release gates."""

import csv
import itertools
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from e10 import c8_x0 as x
from e10 import c8_x0_audit as audit
from e10 import c8_x0_build as build


def test_minimum_interior_vertex_and_endpoints():
    # Physical polynomial is (v−a)^2 + m*μ + 0.1 in reference coordinates.
    a = np.array([0.0, 0.7, -0.5, -1.4, 1.3])
    f = np.zeros((len(a), 48))
    f[:, 0] = np.sqrt(32) * (a * a + 1 / 3 + 0.1)
    f[:, 4] = -2 * a * np.sqrt(32 / 3)
    f[:, 32] = 2 / 3 * np.sqrt(32 / 5)
    f[:, 5] = 0.2 * np.sqrt(32 / 3)
    expected = np.maximum(abs(a) - 1, 0) ** 2 - 0.1
    np.testing.assert_allclose(x.minimum(f), expected, atol=1e-14)
    assert x.minimum(np.zeros((1, 48)))[0] == 0


def test_capacity_is_symmetric_monotone_and_conservative():
    margin = np.random.default_rng(42).random((20, 8))
    margin[:2] = 0
    margin[2, 1:] = 0
    for method in x.METHODS:
        direction = x.directions(margin, method)
        moved = abs(direction) * np.sqrt((1 if method == "exchange" else 3) / 32)
        assert np.all(moved <= margin + 1e-13)
        assert not np.any(direction[:2])
        if method == "exchange":
            np.testing.assert_allclose(direction.sum(-1), 0, atol=1e-13)
            assert not direction[2].any()
            assert np.all((direction * np.arange(8)).sum(-1) >= 0)
            for i in range(3, 20):
                reference = margin[i] * np.sqrt(32)
                # Dual bound via the best constant L1 approximation to μ.
                upper = min(np.dot(reference, abs(np.arange(8) - m)) for m in range(8))
                np.testing.assert_allclose(np.dot(direction[i], np.arange(8)), upper)


def test_energy_neutral_pressure_change_targets_derivative_not_profile():
    shape = (36, 24, 16)
    jac = np.zeros((*shape, 8))
    jac[..., 0] = np.linspace(1, 2, 36)[:, None, None] * np.sqrt(8)
    response = np.zeros_like(jac)
    response[..., 0] = 1
    pressure = 1 + np.arange(36)[:, None, None] ** 2 + np.zeros(shape)
    available = np.ones(shape)
    available[5, 3, 7] = 0
    assert x.target(pressure, response, jac, available, "uniform")[1] == 0
    change, limit = x.target(pressure, response, jac, available, "capacity")
    assert limit > 0 and change[5, 3, 7] == 0
    np.testing.assert_allclose((change * jac[..., 0]).sum((0, 1)), 0, atol=1e-10)
    np.testing.assert_allclose(
        audit.grad(change.mean(1))[x.TARGET], audit.grad(pressure.mean(1))[x.TARGET]
    )
    assert not change[10:].any() and not change[:2].any() and not change[:, :, [0, -1]].any()
    archive = np.zeros((4, *shape, 8))
    archive[3, ..., 0] = pressure * np.sqrt(8)
    updated = archive.copy()
    updated[3, ..., 0] += change * limit * np.sqrt(8)
    state = SimpleNamespace(mass=2.0, origin=SimpleNamespace(jac=jac))
    result = audit.check_pressure(state, archive, updated, change * limit, limit)
    np.testing.assert_allclose(result["gradient_change"], limit)


def test_public_symmetric_gradient_table():
    report = Path(__file__).resolve().parents[1] / "results/E10/c8/x0"

    def read(name):
        with (report / (name + ".csv")).open() as f:
            return list(csv.DictReader(f))

    choice = x.choose([{**r, "limit": float(r["limit"])} for r in read("capacity")])
    assert choice == {"amplitude": 0.05, "method": "exchange", "mix": "capacity"}
    profiles = read("radial")
    rows = read("audit")
    assert len(rows) == 8 and len(profiles) == 288
    for row in rows:
        arm = row["arm"]
        assert row["negative_before"] == row["negative_after"] and float(row["min_fraction"]) > 0.2
        assert float(row["gradient_error"]) < 1e-8 and float(row["raw_charge"]) < 1e-11
        assert float(row["energy_fraction"]) < 1e-11
        a = [r for r in profiles if r["arm"] == arm]
        vals = np.array([float(r["change_Pa_m"]) for r in a])
        base = np.array([float(r["base_Pa_m"]) for r in a])
        np.testing.assert_allclose(vals[4:8], float(row["gradient_change"]) * base[4:8], rtol=1e-10)
        np.testing.assert_array_equal(vals[11:], 0.0)
    assert all(float(r["ratio"]) > 1 and int(r["positive"]) == 0 for r in read("predictions"))


def test_ladder_shared_choice_and_unsafe_overlays():
    cap = [
        {"side": a, "species": b, "method": c, "mix": d, "limit": 0.07}
        for a, b, c, d in itertools.product(x.b.SIGNS, x.SPECIES, x.METHODS, x.MIX)
    ]
    assert x.choose(cap) == {"amplitude": 0.05, "method": "slope", "mix": "uniform"}
    for row in cap:
        if row["mix"] == "capacity" and row["method"] == "exchange":
            row["limit"] = 0.11
    assert x.choose(cap) == {"amplitude": 0.10, "method": "exchange", "mix": "capacity"}
    for row in cap:
        row["limit"] = 0
    assert x.choose(cap) is None
    with pytest.raises(ValueError, match="Incomplete"):
        x.choose(cap[1:])
    for ids in ([1, 1], [9, 1], [0, 2**30]):
        with pytest.raises(ValueError, match="Invalid overlay"):
            build.replace(b"", 0, np.array(ids, dtype="<u4"), np.ones(2))
