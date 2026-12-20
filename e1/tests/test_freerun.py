"""Synthetic replay and scoring. No model selection, data downloads or real predictions."""

import copy
import json
from dataclasses import replace

import numpy as np
import pytest
import torch
from e0 import floor, reference

from forecast.data import GRID, REVISIONS, Run
from forecast.exports import cohort
from forecast.stats import Scales, Transform
from freerun import diagnostics, inputs, rules, runner, score, setup

NAME = "faft-zero-xl-1m"


def fixture(grid=(2, 4, 2)):
    def identity(n):
        return Transform(np.zeros(n), np.ones(n), np.zeros(n, bool))

    scales = Scales("train32", (), identity(9), identity(11), identity(3))
    panel = inputs.Panel(scales, ("fixture",), {})
    f = np.arange(20, 230)
    x = np.zeros((len(f), 9, *grid), dtype=np.float32)
    x[-104:-100] = np.arange(4)[:, None, None, None, None]
    run = Run(
        cohort("validation")[0],
        f,
        f * 2e-6,
        np.repeat(REVISIONS[1], len(f)),
        x,
        np.ones((11, *grid), dtype=np.float32),
        "fixture",
    )
    return panel, run


class Recorder(torch.nn.Module):
    def __init__(self, fail=None):
        super().__init__()
        self.endpoint = NAME, inputs.endpoints()[NAME]["sha256"]
        self.step = torch.nn.Parameter(torch.tensor(0.25))
        self.seen = []
        self.fail = fail
        self.eval()

    def forward(self, history, geo, controls):
        assert not torch.is_grad_enabled()
        assert geo.shape[1] == 11 and controls.shape == (1, 3)
        self.seen.append(history[0, :, 0, 0, 0, 0].tolist())
        result = history[:, -1] + self.step
        if self.fail is not None and len(self.seen) == 3:
            result[:, 0] = self.fail
        return result


def test_frozen_audit():
    assert len(inputs.endpoints()) == 14
    r = setup.frozen()
    assert len(r["flux_scale"]) == 3
    assert all(set(v) == set(rules.POWER) for v in r["power_log_tolerance"].values())
    assert r["plane_count_limit"] == [0, 0, 0, 1, 0, 0]
    assert json.loads(setup.FREEZE.read_bytes())["inputs"]["validation"] == 16
    with pytest.raises(ValueError, match="train32"):
        rules.calibrate({c.sid: {} for c in cohort("validation")})


def test_reject_changed_weights_before_load(tmp_path):
    (tmp_path / (NAME + ".pt")).write_bytes(b"wrong")
    with pytest.raises(ValueError, match="checksum"):
        inputs.restore(tmp_path, NAME, None)


def test_fixed_origin_not_shifted():
    _, run = fixture()
    f, t, r = run.frame, run.time_s, run.revision
    assert inputs.origin(f, t, r) == len(f) - 101
    for field in ("gap", "clock", "revision"):
        i, j, k = f.copy(), t.copy(), r.copy()
        if field == "gap":
            i[-50:] += 1
            j = i * 2e-6
        elif field == "clock":
            j[-10] += 1.1e-7
        else:
            k[-151] = REVISIONS[0]
        with pytest.raises(ValueError):
            inputs.origin(i, j, k)


def test_only_initial_history_is_visible_and_record_is_immutable(tmp_path):
    panel, run = fixture()
    model = Recorder()
    record = runner.replay(model, panel, run, lambda: None)
    assert len(model.seen) == 100
    assert model.seen[0] == [0, 1, 2, 3]
    assert model.seen[4] == [3.25, 3.5, 3.75, 4.0]
    assert record["origin"] == run.frame[-101] and record["failed_lead"] == 0
    np.testing.assert_array_equal(record["frame"], run.frame[-100:])
    run.fields[:-104] = np.nan
    run.fields[-100:] = np.nan
    other = runner.replay(Recorder(), panel, run, lambda: None)
    np.testing.assert_array_equal(record["standardized"], other["standardized"])
    dest = tmp_path / "trajectory.npz"
    runner.save(dest, record)
    with np.load(dest, allow_pickle=False) as archive:
        loaded, reason = score.unpack(archive, run, NAME)
        assert not reason and loaded[-1, 0, 0, 0, 0] == 28
    with pytest.raises(FileExistsError):
        runner.save(dest, record)
    for key in ("frame", "time_s", "sha256", "sid", "marker", "origin"):
        with pytest.raises(ValueError):
            score.unpack({**record, key: 0}, run, NAME)
    with pytest.raises(ValueError):
        runner.replay(Recorder(), panel, replace(run, case=cohort("train32")[0]), lambda: None)


@pytest.mark.parametrize(
    ("bad", "reason"), [(np.inf, "nonfinite"), (np.nan, "nonfinite"), (101.0, "runaway")]
)
def test_numerical_stop_retains_first_failed_frame(bad, reason):
    panel, run = fixture()
    model = Recorder(bad)
    record = runner.replay(model, panel, run, lambda: None)
    assert len(model.seen) == record["failed_lead"] == 3
    z, failure = score.unpack(record, run, NAME)
    assert failure == reason and len(z) == 3
    with pytest.raises(ValueError):
        score.unpack({**record, "failure": "", "failed_lead": 0}, run, NAME)
    with pytest.raises(ValueError):
        score.unpack({**record, "standardized": np.zeros_like(z)}, run, NAME)


def test_horizon_own_mean_unmasked_radial_error_and_crossing():
    _, run = fixture()
    truth = run.fields[-100:]
    truth[:, :, :, :2] = 1
    truth[:, :, :, 2:] = -1
    pred = truth.copy()
    pred[:, 0, 0] += 4
    pred[2:, 1] *= -2
    pred[:, 2] = 0
    out = diagnostics.horizon(truth[0], truth, pred, np.full(9, 2.0))
    a = out["leads"][0]
    assert a["radial_mse"][0] == [4, 0] and a["mse"][0] == 2
    assert a["correlation"][:3] == [1, 1, None] and a["retained_rms"][2] == 0
    assert out["leads"][2]["retained_rms"][1] == 2
    assert out["correlation_crossings"][1]["lead_us"] == 6
    assert out["correlation_crossings"][2]["status"] == "undefined"
    assert out["gkeyll_crossings"][1]["status"] == "not_reached"
    assert diagnostics.first_crossing([0.5, 0.49])["lead_us"] == 4
    assert diagnostics.first_crossing([None, 0.1])["lead_us"] is None
    partial = diagnostics.horizon(truth[0], truth[:2], pred[:2], np.ones(9))
    assert not partial["complete"] and partial["correlation_crossings"][1]["status"] == "truncated"


def test_native_physics_and_support():
    panel, run = fixture(GRID)
    unit = np.ones(GRID)
    geo = {
        "x": np.linspace(0, 0.12, 37),
        "y": np.arange(25.0),
        "z": np.linspace(-np.pi, np.pi, 17),
        "jacobgeo": unit,
        "bmag": unit,
        "b_i": np.stack((0 * unit, 0 * unit, unit)),
        "gij": np.stack((unit, 0 * unit, 0 * unit, unit, 0 * unit, unit)),
    }
    ix, iz = reference.midplane(geo["x"], geo["z"])
    x = run.fields
    x[:, :2] = 2
    x[:, 2:4] = 0
    x[:, 4:8] = 4
    x[:, 8] = np.arange(24.0)[:, None]
    calibration = setup.frozen()
    base = score.baseline(run, geo, calibration)
    np.testing.assert_allclose(base["target"]["Gammae"], -2)
    assert base["pair"]["edge"]["delta"]["Gammai"] == 0
    record = runner.replay(Recorder(), panel, run, lambda: None)
    record["standardized"] = x[-100:].copy()
    result = score.score(record, run, NAME, geo, panel.scales, calibration, base)
    assert not result["failures"] and result["pair"] == base["pair"]
    record["standardized"][5, 0, ix[1], 0, iz] = 0
    result = score.score(record, run, NAME, geo, panel.scales, calibration, base)
    assert "undefined_density_ratio" in result["failures"] and result["pair"] is None
    assert result["validity"]["first_invalid_lead"] == 6
    assert result["validity"]["plane_counts"] == [1, 0, 0, 0, 0, 0]
    assert result["forecast"]["leads"][5]["mse"][0] > 0


def test_variability_without_denominator_substitution():
    def metric(median):
        return {"SOL": {"Qi": {"median_p90": None if median is None else [median, 10]}}}

    for denom, expected in [(2, 1.5), (1e-6, None), (0, None), (None, None)]:
        entry = rules.variability(metric(3), metric(denom), metric(1))["SOL"]["Qi"]
        assert entry["ratio"] == expected and entry["model"]["median_p90"][0] == 3
    assert entry["inconclusive"]


def test_selection_uses_all_runs_all_signed_fluxes_and_power():
    r = setup.frozen()
    signal = {k: 1.0 for k in rules.POWER}
    pair = {
        reg: {"A": signal.copy(), "B": signal.copy(), "delta": {k: 0 for k in rules.FLUX}}
        for reg in reference.LOCATIONS
    }
    outcomes = {c.sid: {"pair": copy.deepcopy(pair), "failures": []} for c in cohort("validation")}
    first = next(iter(outcomes.values()))
    first["pair"]["edge"]["delta"]["Qi"] = r["flux_scale"]["edge"]["Qi"]

    def assess(reset=0.1):
        return rules.assess(outcomes, r, reset=reset, persistence=0.2)

    assert assess()["score"] == pytest.approx(1 / 192)
    assert not assess(0.2)["eligible"]
    for x in outcomes.values():
        x["pair"]["edge"]["A"]["Te_rms"] = 0.2
    assert "edge/Te_rms" in assess()["reasons"] and assess()["score"] is None
    first["failures"] = ["nonfinite"]
    first["pair"] = None
    assert "stability" in assess()["reasons"]
    outcomes.popitem()
    with pytest.raises(ValueError, match="every validation run"):
        assess()


def test_full_panel_required_and_group_reversal_holds_selection():
    calibration = setup.frozen()
    cases = cohort("validation")
    names = list(inputs.endpoints())
    panel = {
        k: {c.sid: {"checkpoint": k, "sid": c.sid, "failures": ["grid"]} for c in cases}
        for k in names
    }
    with pytest.raises(ValueError, match="Incomplete"):
        rules.screen({names[0]: panel[names[0]]}, calibration)
    assert rules.screen(panel, calibration)["finalists"] == []
    for i, name in enumerate(names[:2]):
        for c in cases:
            vals = {k: 1.0 for k in rules.POWER}
            pair = {
                r: {"A": vals, "B": vals, "delta": {k: i for k in rules.FLUX}}
                for r in reference.LOCATIONS
            }
            panel[name][c.sid].update(failures=[], pair=pair)
    assert rules.screen(panel, calibration)["finalists"] == names[:2]
    for c in cases:
        if c.group == cases[0].group:
            panel[names[0]][c.sid]["pair"]["edge"]["delta"]["Qi"] = 1e6
    out = rules.screen(panel, calibration)
    assert out["needs_cross_validation"] and out["finalists"] is None
    panel[names[0]][cases[0].sid]["checkpoint"] = names[1]
    with pytest.raises(ValueError, match="Swapped"):
        rules.screen(panel, calibration)


def test_power_is_not_signed_or_amplitude_difference():
    k = "ne_rms"
    assert rules.power_error({"A": {k: 2}, "B": {k: 1}}, k) == pytest.approx(np.log(4))
    assert rules.power_error({"A": {k: 1}, "B": {k: 2}}, k) == pytest.approx(np.log(4))
    assert rules.power_error({"A": {k: 0}, "B": {k: 2}}, k) is None
    k = "E_y"
    assert rules.power_error({"A": {k: [1, 3]}, "B": {k: [0, 1]}}, k) == pytest.approx(np.log(4))
    # Average signed values before taking the difference.
    assert floor.distance(np.mean([-3, 1]), np.mean([3, -1])) == 2
