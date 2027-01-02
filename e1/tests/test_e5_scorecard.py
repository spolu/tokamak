"""Check the public scorecard without access to archives or checkpoints."""

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from results.E5 import scorecard
from results.E5.grid.curves import read
from scipy.stats import rankdata

from forecast import kl

ROOT = Path(scorecard.__file__).parent / "scorecard"


def test_scorecard_run_coverage_and_forecast_support():
    rows = read(ROOT / "fits.csv")
    assert len(rows) == len(scorecard.NOTES) == 32
    assert {r["model"] for r in rows} == set(scorecard.NOTES)
    assert sum(int(r["targets"]) for r in rows) == 90_600_000
    assert sum(int(r["step"]) for r in rows) == 13_050_000
    for r in rows:
        assert r["note"] == scorecard.NOTES[r["model"]]
        assert int(r["step"]) * int(r["batch"]) == int(r["targets"])
        assert int(r["batch"]) in (4, 8) and int(r["context"]) in (4, 8)
        assert float(r["best_validation_mse"]) <= float(r["validation_mse"])
        assert float(r["four_step_mse"]) == pytest.approx(
            np.mean([float(r[f"lead_{t}us_mse"]) for t in (2, 4, 6, 8)]), rel=1e-12
        )
        for start in ("cold", "warm"):
            n = int(r[start + "_separatrix_runs"])
            assert n == int(r[start + "_flux_n"])
            assert (
                int(r[start + "_flux_within20"])
                <= int(r[start + "_flux_at_least_half"])
                <= n - int(r[start + "_inward"])
            )
            assert int(r[start + "_profiles"]) <= min(
                int(r[f"{start}_{s}_runs"]) for s in ("edge", "separatrix", "sol")
            )
        if r["warm_eligible"] == "True":
            assert r["warm_stable"] == r["warm_grid"] == "16"
            assert r["warm_power_pass"] == r["warm_power_resolved"] == "21"
        if r["warm_power_resolved"] == "0":
            assert not r["warm_power_pass"]


def test_m222_terminal_settings_and_auxiliary_coefficients():
    rows = {r["model"]: r for r in read(ROOT / "fits.csv")}
    expected = {
        "m222": (4, "MSE", None),
        "mo-d": (4, "MSE + R", 1.0),
        "mr-010": (4, "MSE + R", 0.1),
        "mr-030": (4, "MSE + R", 0.3),
        "mf-f": (2, "Relative L2", None),
        "mf-g": (2, "Radial MSE", None),
        "mf-h": (2, "MSE + TV", 1.2965729055765691e-5),
        "mf-i": (2, "MSE + Qi", 2.4190436539957947e-9),
        "mk-k": (4, "½(M+cF) + R", 1.0),
        "mk-l": (4, "cF + R", 1.0),
    }
    for model, (ranks, loss, coefficient) in expected.items():
        row = rows[model]
        assert (row["width"], row["depth"], row["parameters"]) == ("192", "6", "3615240")
        assert (row["context"], row["batch"], row["sampling"]) == ("4", "8", "85/10/5")
        assert row["step"] == row["best_step"] == "400000"
        assert int(row["ranks"]) == ranks and row["loss"] == loss
        assert row["auxiliary_coefficient"] == ("" if coefficient is None else str(coefficient))
        if model in ("mk-k", "mk-l"):
            assert "c = 2.03321172259754" in row["note"]


def test_scorecard_rejects_mismatched_realizability_preflight():
    model = "mr-010"
    settings = {
        "initial_sha256": "a" * 64,
        "world": 4,
        "objective": "mse+realizability",
        "overlap_policy": scorecard.m_overlap.policy(model),
    }
    probe = settings | {"ranks": 4, "overlap_policy": scorecard.m_overlap.policy("mr-030")}
    with pytest.raises(ValueError, match="preflight penalty"):
        scorecard.loss_settings(model, {"settings": settings}, probe, ROOT)
    with pytest.raises(ValueError, match="codec or realizability"):
        scorecard.loss_settings(model, {"settings": probe}, probe, ROOT)


def test_scorecard_rejects_changed_fghi_coefficient_or_objective(monkeypatch):
    policy = {"loss": {"coefficient": 0.05}}
    monkeypatch.setattr(scorecard, "load", lambda _: {"initial_sha256": "a" * 64})
    monkeypatch.setattr(scorecard.exports, "digest", lambda _: "b" * 64)
    monkeypatch.setattr(scorecard.m_fghi, "policy", lambda *_: policy)
    settings = {
        "initial_sha256": "a" * 64,
        "world": 2,
        "objective": "mse+temperature-variance",
        "fghi_policy": policy,
    }
    probe = settings | {"ranks": 2, "fghi_policy": {"loss": {"coefficient": 0.025}}}
    with pytest.raises(ValueError, match="loss or calibration"):
        scorecard.loss_settings("mf-h", {"settings": settings}, probe, ROOT)
    probe.update(objective="mse+ion-heat", fghi_policy=policy)
    with pytest.raises(ValueError, match="Wrong loss"):
        scorecard.loss_settings("mf-h", {"settings": settings}, probe, ROOT)


@pytest.mark.parametrize("model", ["mk-k", "mk-l"])
def test_scorecard_binds_kl_policy_calibration_and_ranks(tmp_path, model):
    sizes = [823] * 219 + [766]
    info = {
        "design": kl._design(),
        "sizes": sizes,
        "initial_sha256": "a" * 64,
        "draw_sha256": hashlib.sha256(kl._draws(sizes).tobytes()).hexdigest(),
        "mean_gradient_norms": {"mse": 2.03321172259754, "relative": 1.0},
        "coefficient": 2.03321172259754,
    }
    path = tmp_path / "kl.json"
    path.write_text(json.dumps(info))
    policy = scorecard.m_kl.policy(model, info, scorecard.exports.digest(path))
    shared = {
        "initial_sha256": info["initial_sha256"],
        "objective": policy["objective"],
        "kl_policy": policy,
        "history": 4,
        "startup_mix": True,
    }
    cfg = shared | {
        "world": 4,
        "patch": [2, 2, 2],
        "token_grid": [18, 12, 8],
        "updates": 400_000,
        "batch": 8,
        "startup": {"sampling": "uniform_run_then_85pct_all_10pct_first100_5pct_first20"},
        "devices": list(scorecard.m_kl.DEVICES[model]),
    }
    identity = {"settings": cfg, "model": {"width": 192, "depth": 6}, "history": 4}
    probe = shared | {"ranks": 4, "local_batch": 2, "run": model, "size": model}
    assert scorecard.loss_settings(model, identity, probe, tmp_path)[1] == 1.0
    with pytest.raises(ValueError, match="loss or calibration"):
        bad = probe | {"kl_policy": policy | {"alpha": 0.25}}
        scorecard.loss_settings(model, identity, bad, tmp_path)
    with pytest.raises(ValueError, match="loss or calibration"):
        bad = cfg | {"kl_policy": policy | {"penalty": {"weight": 0.3}}}
        scorecard.loss_settings(model, identity | {"settings": bad}, probe, tmp_path)
    with pytest.raises(ValueError, match="Wrong M222 settings"):
        bad = cfg | {"world": 2, "devices": cfg["devices"][:2]}
        probe2 = probe | {"ranks": 2, "local_batch": 4}
        scorecard.loss_settings(model, identity | {"settings": bad}, probe2, tmp_path)
    path.write_text(json.dumps(info, indent=2))
    with pytest.raises(ValueError, match="loss or calibration"):
        scorecard.loss_settings(model, identity, probe, tmp_path)


def test_reconstruct_six_scores_and_association_from_run_table():
    rows = read(ROOT / "fits.csv")
    by_run = read(ROOT / "site-errors-by-run.csv")
    assert len(by_run) == len(rows) * 16 * 3 * 3
    correlations = read(ROOT / "correlations.csv")
    assert len(correlations) == 12
    assert {(a["start"], a["site"], a["support"]) for a in correlations} == {
        (start, site, support)
        for start in ("cold", "warm")
        for site in ("edge", "separatrix", "sol")
        for support in ("available", "complete")
    }
    for a in correlations:
        y = []
        x = []
        start, site = a["start"], a["site"]
        for r in rows:
            sub = [
                o
                for o in by_run
                if o["model"] == r["model"]
                and o["site"] == site
                and o["window"] == ("tail" if start == "cold" else "warm")
            ]
            assert len({o["run"] for o in sub}) == len(sub) == 16
            assert all(bool(o["site_error"]) != bool(o["gap"]) for o in sub)
            valid = [float(o["site_error"]) for o in sub if not o["gap"]]
            key = start + "_" + site
            assert len(valid) == int(r[key + "_runs"])
            if not valid:
                assert not r[key + "_site_error"]
                continue
            assert float(r[key + "_site_error"]) == pytest.approx(
                sum(valid) / len(valid), rel=1e-12
            )
            if a["support"] == "available" or len(valid) == 16:
                x.append(float(r["validation_mse"]))
                y.append(float(r[key + "_site_error"]))
        assert len(y) == int(a["models"])
        assert np.corrcoef(rankdata(x), rankdata(y))[0, 1] == pytest.approx(float(a["spearman"]))


def test_heating_never_averages_a_partial_shape_panel():
    cases = []
    panel = {}
    for shape in range(4):
        for mw in (0.1, 1.0):
            sid = (shape, mw)
            cases.append(SimpleNamespace(kappa=shape, delta=0, power=mw, sid=sid))
            panel[sid, "age", 12] = ([1, 1, mw * 100], [1, 1, 80 - mw * 10], "")
    row = scorecard.heating(cases, panel)
    assert row["gkeyll_heating_eV"] == 90 and row["cold_heating_eV"] == -9
    panel[(3, 1.0), "age", 12] = ([1, 1, 100], None, "density")
    row = scorecard.heating(cases, panel)
    assert row["cold_heating_pairs"] == 3 and row["cold_heating_eV"] is None
