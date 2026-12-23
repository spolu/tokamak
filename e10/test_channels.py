"""Synthetic and aggregate-only tests for the particle / energy comparison."""

import json
from pathlib import Path

import numpy as np
import pytest

from .channel_control import by_drift, cut
from .channel_scan import shared
from .channel_summary import decompose, joint, load, main
from .channels import LOCATIONS, UNIT, gradient, pairs, stats, windows
from .test_xl import fixture

HERE = Path(__file__).resolve().parents[1] / "results/E10/channels"


def test_covariance_and_drift_splits_differ():
    rng = np.random.default_rng(42)
    n, t, v, g = rng.normal(size=(4, 100, 3, 24))
    n += 10
    t += 150
    v += np.arange(100)[:, None, None]
    g -= 30
    w = rng.uniform(0.5, 1, (3, 24))
    w /= w.sum(1, keepdims=True)
    gamma = n * (v + g)
    a = stats(n, t, gamma, v, g, w)
    b = by_drift(n, t, v, g, w)
    np.testing.assert_allclose(a["Gamma"], b["N_full"])
    np.testing.assert_allclose(a["G"], b["N_turbulent"])
    np.testing.assert_allclose(a["F"], b["F_full"])
    np.testing.assert_allclose(a["Q"] + a["C"], b["F_exb"] + b["F_gradB"])
    assert np.all(abs(a["G"] - a["joint_G"]) > 1e-4)
    assert np.all(abs(a["Q"] - b["F_turbulent"]) > 1e-4)
    for i in range(3):
        cov = np.cov([t[:, i].ravel(), gamma[:, i].ravel()], ddof=0, aweights=np.tile(w[i], 100))
        assert a["Q"][i] == pytest.approx(UNIT * cov[0, 1])


def test_only_strictly_outward_pairs_count():
    n = np.array([[2, 2, 2, 2, 0, 2, 1], [1, 1, 1, -1, 1, 1, 1]])
    f = np.array([[1, 2, -1, 1, 1, 0, 1], [2, 1, 2, 2, 2, 2, 2]])
    result = joint(n, f)
    assert result["strict"] == 1 and result["up_down"] == 4
    assert result["nonoutward"] == 4 and result["ties"] == 1
    assert result["same_sign"] == 2
    t = np.array([[1, 5, 4, 0, 3, 7, 9], [3, 4, 5, 6, 7, 8, 1]])
    q = f - UNIT * n * t
    budget = decompose(t, n, q, f)
    assert budget["via_T"] + budget["via_Gamma"] + budget["via_Q"] == pytest.approx(budget["dF"])


def test_no_crossing_and_signed_gradient():
    w = windows(550, 712)
    assert w["common"] == slice(350, 550) and w["terminal"] == slice(512, 712)
    assert w["early"].stop == w["late"].start and w["late"].stop == 550
    with pytest.raises(ValueError):
        windows(199, 200)
    with pytest.raises(ValueError):
        windows(400, 200)
    d = gradient(
        {
            "n": np.array([0.2, 0.1, 0.05]),
            "T": np.array([120.0, 100.0, 99.0]),
            "Gamma": np.ones(3),
            "Q": -np.ones(3),
        },
        0.025,
    )
    assert d["D"] == pytest.approx(0.25) and d["chi"] < 0
    assert d["Tedge_sep"] == pytest.approx(1.2)


def test_adjacent_rings_and_odd_magnetic_gradient():
    raw, geo, _ = fixture()
    geo["bmag"][:] = 1 + 0.03 * (np.arange(16) - 7.5) ** 2
    geo["jacobgeo"][:] = 1
    low, high = [cut(raw[None], geo, j) for j in (7, 8)]
    np.testing.assert_allclose(low.grad_b, -high.grad_b, atol=1e-12)
    assert np.all(abs(low.grad_b) > 0)
    np.testing.assert_array_equal(low.fields[0, 8], raw[8, [5, 12, 26], :, 7])
    np.testing.assert_array_equal(high.fields[0, 8], raw[8, [5, 12, 26], :, 8])


def test_public_coverage_and_identities():
    roster = pairs()
    assert len(roster) == 116
    assert all(
        n.delta == -p.delta < 0 and n.kappa == p.kappa and n.power == p.power for n, p in roster
    )
    coverage = load(HERE / "coverage.csv")
    assert len(coverage) == 236 and sum(r["matched"] == "False" for r in coverage) == 4
    ledger = json.loads((HERE / "checks.json").read_bytes())
    assert max(x for k, x in ledger["max_relative_rms"].items() if k.startswith("rebuild")) < 1e-6
    runs = load(HERE / "runs.csv")
    assert len(runs) == 232 * 5 * 3
    for s in ("i", "e"):
        a = {
            k: np.array([float(r[k + s]) for r in runs])
            for k in ("G", "flow", "gradB", "Gamma", "F", "Q", "C", "T", "uN", "uF", "n", "U")
        }
        np.testing.assert_allclose(a["Gamma"], a["G"] + a["flow"] + a["gradB"], atol=2e-6)
        np.testing.assert_allclose(a["F"], a["Q"] + a["C"], atol=2e-5)
        np.testing.assert_allclose(a["C"], UNIT * a["T"] * a["Gamma"], rtol=3e-8)
        np.testing.assert_allclose(a["uN"] * a["n"], a["Gamma"], rtol=3e-8)
        np.testing.assert_allclose(a["uF"] * a["U"], a["F"], rtol=3e-8)


def test_rebuild_aggregate_results_and_direction(tmp_path):
    main(HERE, tmp_path)
    for name in ("joint", "summary", "budget", "mirror-summary"):
        path = tmp_path / (name + ".csv")
        assert path.read_bytes() == (HERE / path.name).read_bytes()
    selected = [
        r
        for r in load(HERE / "joint.csv")
        if r["panel"] == "new" and r["window"] == "common" and r["MW"] == "all"
    ]
    for site, events in zip(LOCATIONS, (0, 0, 12), strict=True):
        table = {r["comparison"]: r for r in selected if r["site"] == site}
        for r in table.values():
            assert (
                sum(int(r[k]) for k in ("up_up", "up_down", "down_up", "down_down", "ties")) == 92
            )
            assert int(r["both_outward"]) + int(r["nonoutward"]) == 92
        assert int(table["ion"]["strict"]) == events == int(table["stored"]["strict"])
        if site == "sep":
            assert all(int(table[k]["up_up"]) == 92 for k in ("stored", "ion", "speeds", "m9"))
            assert int(table["ion"]["both_outward"]) == 78 and int(table["sum"]["strict"]) == 10
    compare = {
        r["ring"]: r
        for r in load(HERE / "mirror-summary.csv")
        if r["site"] == "sep"
        and r["species"] == "i"
        and r["component"] == "full"
        and r["window"] == "terminal"
    }
    assert int(compare["8"]["up_up"]) == int(compare["7"]["down_down"]) == 12
    assert int(compare["mean"]["strict"]) == 4


def test_scan_intersects_clocks_without_crossing_revision():
    a, b = pairs()[0]

    def clock(start, stop, rev):
        t = np.arange(stop)
        return t, t * 2e-6, np.where(t < start, "old", rev)

    clocks = {a: clock(100, 560, "last"), b: clock(300, 600, "last")}
    assert shared(clocks)[a.kappa] == slice(360, 560)
    clocks[b] = clock(462, 600, "last")
    assert shared(clocks)[a.kappa] == slice(462, 560)
    clocks[b] = clock(560, 600, "last")
    with pytest.raises(ValueError, match="No shared"):
        shared(clocks)
    clocks[b] = clock(100, 600, "other")
    with pytest.raises(ValueError, match="Mixed solver"):
        shared(clocks)


def test_controlled_triangularity_scan():
    rows = load(HERE / "scan.csv")
    assert {r["run"] for r in rows} == {c.sid for pair in pairs() for c in pair}
    scans = {}
    for r in rows:
        scans.setdefault((r["kappa"], r["MW"]), {})[float(r["delta"])] = r
    assert len(scans) == 32
    assert {int(r["frames"]) for r in rows} == {98, 114, 161, 164, 166, 200}
    for k in {r["kappa"] for r in rows}:
        assert len({r["frames"] for r in rows if r["kappa"] == k}) == 1
    ends = []
    complete = []
    for scan in scans.values():
        assert set(scan) == {-d for d in scan}
        assert len(scan) in (6, 8)
        rho = [float(scan[d]["rho"]) for d in sorted(scan)]
        assert not np.all(np.diff(rho) < 0)
        ends.append(rho[0] > rho[-1])
        for d in sorted(scan):
            if d < 0:
                for key in ("Gammai", "Fi"):
                    assert float(scan[d][key]) > float(scan[-d][key])
        if len(scan) == 8:
            complete.append(scan)
    assert sum(ends) == 31 and len(complete) == 20
    for sign, falls in ((-1, 11), (1, 28)):
        change = [
            float(r[0.60 * sign]["low_rho"]) - float(r[0.15 * sign]["low_rho"])
            for r in scans.values()
            if 0.15 in r
        ]
        assert len(change) == 29 and sum(x < 0 for x in change) == falls
    pt = np.array([[float(r[d]["low_rho"]) for d in (0.15, 0.30, 0.45, 0.60)] for r in complete])
    np.testing.assert_allclose(pt.mean(0), [0.1358, 0.1166, 0.1063, 0.0857], atol=0.00005)
    assert np.sum(np.all(np.diff(pt, axis=1) < 0, axis=1)) == 10
