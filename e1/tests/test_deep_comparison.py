from types import SimpleNamespace

import numpy as np
import pytest
from results.E5.deep import compare


def record(name, step, scope="monitor", value=1.0, count=16):
    batch = compare.DESIGNS[name][4]
    row = {"model": name, "step": step, "targets": step * batch, "scope": scope}
    support = ((count,) * 16, (count,) * 16)
    return row, np.full((3, 16), value), support


def test_match_steps_and_exposure_without_interpolation_or_reusing_monitor():
    data = [
        record(compare.DEEP, 50_000, value=1.5),
        record(compare.DEEP, 50_000, "full", value=1.0),
        record(compare.C, 50_000, value=2.0),
        record(compare.C, 100_000, value=1.0),
        record(compare.C, 100_000, "full", value=4.0),
        record(compare.XL, 50_000, value=2.5),
        record(compare.XL, 50_000, "full", value=2.0),
    ]
    rows = list(compare.pairs(data))
    assert len(rows) == 5
    assert [(r["match"], r["scope"], r["against"]) for r in rows] == [
        ("step", "monitor", compare.C),
        ("step", "monitor", compare.XL),
        ("step", "full", compare.XL),
        ("targets", "monitor", compare.C),
        ("targets", "full", compare.C),
    ]
    assert rows[0]["reset_change_pct"] == -25.0 and rows[0]["reset_wins"] == 16
    assert rows[0]["other_targets"] == 200_000 and rows[0]["targets"] == 400_000
    assert rows[-2]["four_change_pct"] == 50.0 and rows[-2]["four_wins"] == 0
    assert rows[-1]["lead4_change_pct"] == -75.0 and rows[-1]["lead4_wins"] == 16
    assert rows[-1]["other_step"] == 100_000 and rows[-1]["step"] == 50_000


def test_reset_components_weight_runs_equally_and_reconcile_mean_and_fluctuations():
    cases = [SimpleNamespace(sid=str(i), group=g) for i, g in enumerate(("a", "b"))]
    panel = {
        "by_run": [
            {
                "sid": case.sid,
                "origins": 100 * n,
                "errors": [[n, 3 * n]],
                "details": {"mean_mse": [n, n], "fluctuation_mse": [0, 2 * n]},
            }
            for case, n in zip(cases, (1, 3), strict=True)
        ]
    }
    fields = ("n", "phi")
    rows = list(compare.reset_components(panel, fields, cases, validation=True))
    assert len(rows) == 9 and rows[0]["reset"] == 4
    assert rows[-1]["group"] == "b" and rows[-1]["fluctuation_mse"] == 6
    assert len(list(compare.reset_components(panel, fields, cases, validation=False))) == 3
    panel["by_run"][1]["details"]["mean_mse"][1] = 4
    with pytest.raises(AssertionError):
        list(compare.reset_components(panel, fields, cases, validation=True))


def test_reset_monitors_pair_same_step_and_exclude_full_scores_and_future_controls():
    rows = [
        {"step": "0", "scope": "monitor", "train": "1", "reset": "1"},
        {"step": "50000", "scope": "full", "train": "", "reset": ".06"},
        {"step": "100000", "scope": "monitor", "train": ".01", "reset": ".03"},
        {"step": "100000", "scope": "full", "train": ".02", "reset": ".04"},
        {"step": "50000", "scope": "monitor", "train": ".03", "reset": ".05"},
    ]
    assert compare.reset_monitors(rows, 0) == []
    assert compare.reset_monitors(rows, 50000) == [(50, 0.03, 0.05)]
    assert compare.reset_monitors(rows, 100000) == [(50, 0.03, 0.05), (100, 0.01, 0.03)]


def test_reject_duplicate_and_unpaired_validation_windows():
    deep = record(compare.DEEP, 10_000)
    with pytest.raises(ValueError, match="Duplicate"):
        list(compare.pairs([deep, deep]))
    with pytest.raises(ValueError, match="windows"):
        list(compare.pairs([deep, record(compare.C, 20_000, count=15)]))
    assert not list(compare.pairs([deep, record(compare.C, 30_000)]))
    assert not list(compare.pairs([record(compare.DEEP, 0), record(compare.C, 0)]))
