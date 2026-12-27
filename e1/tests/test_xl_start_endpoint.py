"""XL endpoint controls: paired targets, distinct warm inputs, signed heating."""

import json
from copy import deepcopy

import numpy as np
import pytest
import xl_start as xs
from forecast import exports
from freerun import startup_metrics as sm

from results.E5 import endpoints, physics
from results.E5.startup import endpoint as ep


def observations(slots):
    n = 600
    truth = np.arange(n * 3 * len(sm.TRACE), dtype=float).reshape(n, 3, -1)
    record = {"truth_trace": truth, "frame": np.arange(n), "revision": np.zeros(n)}
    for key in ("age", "tail", "warm"):
        fields = np.zeros((len(sm.METRICS), 34))
        rows = truth[-100 - slots : -100] if key == "warm" else truth[:1]
        for field in ("ne", "Te", "Ti"):
            fields[sm.METRICS.index(field), [4, 11, 25]] = rows[:, :, sm.TRACE.index(field)].mean(0)
        record[key + "_I_values"] = fields
        record[key + "_B_values"] = np.ones_like(fields)
        record[key + "_C_values"] = np.full_like(fields, slots)
    return record


def test_history_inputs_and_references():
    records = {run: observations(xs.schedule(run).history) for run in xs.RUNS}
    ep.check_references(records)
    for key in (
        "revision",
        "truth_trace",
        "age_I_values",
        "tail_I_values",
        "warm_B_values",
        "warm_I_values",
    ):
        bad = deepcopy(records)
        bad[ep.D][key].flat[0] += 1
        with pytest.raises(AssertionError):
            ep.check_references(bad)
    for run in (ep.C, ep.D):
        records[run]["warm_I_values"] = records[ep.A]["warm_I_values"]
    with pytest.raises(AssertionError):
        ep.check_references(records)


def test_response_excludes_observed_initial_and_retains_missing():
    cases = exports.cohort("validation")
    traces = {}
    for case in cases:
        for name in ("Gkeyll", *xs.RUNS):
            scale = -1 if name == ep.D else 1
            values = np.arange(500)[:, None] * scale * case.power * np.ones((1, 3))
            values[0] = np.nan
            traces[case.sid, name] = values
    traces["00046", ep.B][20, 1] = np.nan
    rows = list(ep.response(cases, traces))
    assert len(rows) == 4 * len(ep.BANDS) * 3
    for row in rows:
        expected = 0.9 * (row["first_frame"] + row["last_frame"]) / 2
        assert row["Gkeyll"] == pytest.approx(expected)
        assert row[ep.D] == pytest.approx(-expected)
    assert sum(row[ep.B] is None for row in rows) == 2
    with pytest.raises(ValueError, match="Missing validation"):
        list(ep.response([c for c in cases if c.sid != "00046"], traces))
    traces["00046", ep.B] = traces["00046", ep.B][:-1]
    with pytest.raises(ValueError, match="Incomplete trajectory"):
        list(ep.response(cases, traces))


def test_separatrix_missing_is_not_zero_or_a_partial_median():
    rows = []
    for case in exports.cohort("validation"):
        for window in endpoints.WINDOWS:
            blocked = case.sid == "00224" and window == "tail"
            for metric in ("ne", "ne_rel", "vr_rms", "exb_corr", "exb_turb", "Qe"):
                rows.append(
                    {
                        "site": "separatrix",
                        "cell": "12",
                        "run": case.sid,
                        "metric": metric,
                        "kappa": case.kappa,
                        "delta": case.delta,
                        "power_MW": case.power,
                        "window": window,
                        "B": "1",
                        "base": "1",
                        "boost": "" if blocked else "1",
                    }
                )
    pair = ep.PAIRS[4]
    with pytest.raises(ValueError):
        list(endpoints.transport(rows, models=pair))
    panel = list(endpoints.transport(rows, models=pair, allow_missing=True))
    assert len(panel) == 144
    tail = [r for r in panel if r["window"] == "tail"]
    ref = {r["run"]: r for r in tail if r["model"] == "Gkeyll"}
    sub = [r for r in tail if r["model"] == ep.B]
    (gap,) = [r for r in sub if r["run"] == "00224"]
    assert gap["ratio"] is gap["half"] is gap["exb_turb"] is None
    with pytest.raises(ValueError, match="Missing separatrix"):
        endpoints.flux_summary(sub, ref)
    summary = endpoints.flux_summary(sub, ref, allow_missing=True)
    assert summary["half"] == summary["separatrix_support"] == 15
    assert summary["median_ratio"] is summary["Qe_median_abs_error"] is None
    with pytest.raises(ValueError, match="Missing paired"):
        endpoints.flux_summary(sub[:-1], ref, allow_missing=True)
    next(r for r in rows if r["boost"] == "")["boost"] = "1"
    with pytest.raises(ValueError):
        list(endpoints.transport(rows, models=pair, allow_missing=True))


@pytest.mark.parametrize("slots", (4, 8))
def test_whole_trajectory_grid_uses_pair_tags_and_distinct_runs(slots):
    cases = exports.cohort("validation")
    pair = ep.PAIRS[slots]
    rows = [
        {
            "run": case.sid,
            "model": tag,
            "field": field,
            "window": "trajectory",
            "complete": "1",
            "grid_fail": str(int(tag == "boost" and case == cases[0])),
        }
        for tag in pair
        for case in cases
        for field in ep.reference.POSITIVE
    ]
    rows.append(dict(rows[0], window="tail", grid_fail="1"))
    assert ep.cold_passes(rows, pair, cases) == {pair["base"]: 16, pair["boost"]: 15}
    for bad in (rows[1], dict(rows[0], complete="0"), dict(rows[0], model=pair["base"])):
        with pytest.raises(ValueError, match="whole-trajectory"):
            ep.cold_passes([bad, *rows[1:]], pair, cases)


def test_early_stop_replays_terminal_not_selected(tmp_path):
    (tmp_path / "scores").mkdir()
    plan = physics.schedule(ep.D)
    assert plan.history == 8 and plan.startup_mix
    rows = []
    for step, loss in zip(plan.select_at[:4], [1, 1.1, 1.2, 1.3], strict=True):
        row = {"step": step, "scope": "full", "valid_loss": loss}
        (tmp_path / f"scores/{step:06}.json").write_text(json.dumps({"curve": row}))
        rows.append(row)
    selection = {"selected": rows[0], "terminal": rows[-1], "reason": "early_stop"}
    physics.verify_terminal(ep.D, tmp_path, selection)
    with pytest.raises(ValueError):
        physics.verify_terminal(ep.D, tmp_path, dict(selection, terminal=rows[0]))
    with pytest.raises(ValueError, match="reweighted XL"):
        physics.export(tmp_path, tmp_path, alternative=ep.A)
