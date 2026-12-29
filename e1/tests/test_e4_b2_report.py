"""The primary E4-B2 pair differs in M3 input, not M3 supervision."""

from importlib import import_module

import numpy as np
import pytest

report = import_module("results.E4-B2.compare")
endpoint = import_module("results.E4-B2.endpoint")


def test_physical_pair_names_use_their_own_c8_schedule():
    groups = endpoint.physics.M3_PAIRS
    assert tuple(groups[report.I].values()) == (report.E, report.I)
    assert tuple(groups[report.EI].values()) == (report.AUX, report.EI)
    for name in report.LABELS:
        plan = endpoint.physics.schedule(name)
        assert plan.batch == plan.history == 8
        assert plan.updates == 400000 and not plan.startup_mix


def test_terminal_tables_separate_reset_and_lead_and_preserve_paired_cases(monkeypatch, tmp_path):
    cases = endpoint.exports.cohort("validation")
    models = list(report.LABELS)
    step = 400000

    def fake_read(path):
        if path.name == "selection.json":
            return {"terminal": {"step": step}}
        scale = 1 + models.index(path.parents[1].name)
        record = {"curve": {"valid_loss": scale, "valid_h4_loss": 3.5, "valid_lead_4": 5}}
        for name, leads, n in (("validation", [scale], 759), ("four", [2, 3, 4, 5], 756)):
            record[name] = {
                "origins": n * 16,
                "lead_mse": leads,
                "by_run": [
                    {"sid": c.sid, "origins": n, "errors": [[v] * 9 for v in leads]} for c in cases
                ],
            }
        return record

    monkeypatch.setattr(endpoint.endpoints, "read", fake_read)
    monkeypatch.setattr(endpoint.physics, "verify_terminal", lambda *_: None)
    tables = endpoint.terminal_forecasts(tmp_path, tmp_path, cases)
    assert [len(tables[k]) for k in ("fields", "cases", "changes")] == [45, 80, 112]
    assert tables["fields"][0]["reset"] == 1
    assert tables["cases"][0]["lead1"] == 2
    assert tables["cases"][0]["four"] == 3.5
    assert tables["changes"][0]["reset"] == pytest.approx(4 / 5 - 1)
    assert tables["changes"][0]["lead4"] == 0
    step = 350000
    with pytest.raises(ValueError, match="Unequal terminal"):
        endpoint.terminal_forecasts(tmp_path, tmp_path, cases)


def test_flux_comparison_keeps_negative_and_missing_values(monkeypatch, tmp_path):
    cases = endpoint.exports.cohort("validation")[:1]
    rows = {
        folder: [
            {"window": w, "run": cases[0].sid, "model": model, "ratio": v, "exb_turb": v}
            for w in endpoint.endpoints.WINDOWS
            for model, v in values
        ]
        for folder, values in {
            "c8": [("Gkeyll", "1"), (report.BASE, "1.5")],
            "species": [("Gkeyll", "1"), (report.E, "-0.01"), (report.I, "0")],
            "history": [("Gkeyll", "1"), (report.AUX, ""), (report.EI, "1.1")],
        }.items()
    }
    monkeypatch.setattr(endpoint.endpoints, "load", lambda p, name: rows[p.name])
    actual = endpoint.flux_ratios(tmp_path, cases)
    np.testing.assert_array_equal(actual[:, 0], [[1.5, -0.01, 0.0, 1.1, np.nan]] * 3)
    rows["species"][0]["exb_turb"] = "2"
    with pytest.raises(ValueError, match="Different Gkeyll"):
        endpoint.flux_ratios(tmp_path, cases)
    rows["species"].pop(0)
    with pytest.raises(ValueError, match="Incomplete flux"):
        endpoint.flux_ratios(tmp_path, cases)


def test_warm_verification_checks_m3_even_for_supervision_only():
    arm = endpoint.e4_fields.ARMS[report.AUX]
    x = np.broadcast_to(np.float32(0), (100, 9, 36, 24, 16))
    rec = {
        "origin": 506,
        "history": np.arange(499, 507),
        "standardized": x,
        "standardized_m3": x[:, :4],
        "m3_fields": arm.fields,
        "failure": "",
        "failed_lead": 0,
    }
    endpoint.check_warm(rec, arm)
    for broken in ({"history": rec["history"] + 1}, {"m3_fields": arm.fields[::-1]}):
        with pytest.raises(ValueError, match="mismatched"):
            endpoint.check_warm(rec | broken, arm)
    rec["standardized_m3"] = np.broadcast_to(np.float32(101), x[:, :4].shape)
    with pytest.raises(ValueError, match="numerical failure"):
        endpoint.check_warm(rec, arm)


def test_contrasts_do_not_pair_scopes_or_interpolate_missing_steps():
    p = np.ones((3, 16))
    rows = {
        (report.BASE, "monitor", 0): p,
        (report.EI, "monitor", 0): p,
        (report.EI, "full", 50000): 2 * p,
        (report.AUX, "monitor", 50000): p,
        (report.AUX, "full", 100000): p,
    }
    assert list(report.contrasts(rows)) == []
    rows[report.AUX, "full", 50000] = p.copy()
    rows[report.AUX, "full", 50000][0, 0] = 33
    (pair,) = report.contrasts(rows)
    assert pair["targets"] == 400000 and pair["scope"] == "full"
    assert pair["baseline"] == report.AUX and pair["alternative"] == report.EI
    assert pair["reset_wins"] == 1 and pair["reset_change"] == pytest.approx(-1 / 3)
    assert pair["lead4_wins"] == 0 and pair["lead4_change"] == 1
    for bad in (p * np.nan, -p, p[:, :-1], p * 0):
        rows[report.AUX, "full", 50000] = bad
        with pytest.raises(ValueError, match="Invalid E4-B2"):
            list(report.contrasts(rows))


def test_interaction_keeps_each_simulation_and_lead():
    ids = list(range(16))
    base = np.ones((3, 16))
    effect = np.arange(48).reshape(3, 16)
    scores = {
        (report.BASE, "full", 50000): base,
        (report.E, "full", 50000): base + 2,
        (report.I, "full", 50000): base + 4,
        (report.EI, "full", 50000): base + 6 + effect,
        (report.AUX, "full", 50000): base * 2,
    }
    rows = list(report.interactions(scores, ids))
    assert [r["sid"] for r in rows] == ids
    np.testing.assert_array_equal([[r[m] for r in rows] for m in report.METRICS], effect)
    del scores[report.I, "full", 50000]
    assert list(report.interactions(scores, ids)) == []


def test_m3_reduction_never_uses_common_nine():
    four = np.arange(16 * 4 * 2).reshape(16, 4, 2)
    record = {
        "validation": {"by_run": [{"m3_errors": [[1, 2]]} for _ in range(16)]},
        "four": {"by_run": [{"m3_errors": row} for row in four]},
    }
    summary = report.m3_scores(record, ("par", "perp"))
    np.testing.assert_array_equal(summary[:, 0], [1, 2])
    np.testing.assert_array_equal(summary[:, 1], four.mean((0, 1)))
    np.testing.assert_array_equal(summary[:, 2], four[:, -1].mean(0))
    record["four"]["by_run"].pop()
    with pytest.raises(ValueError, match="M3"):
        report.m3_scores(record, ("par", "perp"))
