"""Matched MSE, checkpoint identity, and offline queue accounting for the norm sweep."""

import json

import pytest
from results.E5.norms import curves
from results.E5.norms.estimate import Timing, estimate


def test_original_gate_and_helper_queue():
    groups = [Timing(36, 78, 14)] * 3
    probe = [8.9, 8.95]
    fixed = estimate(groups, probe)
    shared = estimate(groups, probe, helpers=True)
    assert fixed["two_gpu_scoring_h"] == pytest.approx((14240 / 8.9 + 90) * 60 / 3600)
    assert fixed["original_gate_h"] == pytest.approx(30.1666666667)
    assert fixed["queue_with_allowance_h"] == pytest.approx(
        fixed["original_gate_h"] + next(groups[0].releases())
    )
    # No help before all training groups finish. At most eight concurrent panels after that.
    train, panel = fixed["training_h"], fixed["panel_h"]
    assert train + (120 * panel - 2 * train) / 8 + 2 <= shared["queue_with_allowance_h"] < 22
    assert shared["training_h"] == pytest.approx(
        (1_600_000 / 36 + 1.2 * (41 * 4800 + 8 * (12144 + 4 * 12096) + 173963) / 78 + 40 * 14)
        / 3600
    )
    with pytest.raises(ValueError):
        estimate(groups, [float("nan"), 8.95])
    with pytest.raises(ValueError):
        estimate(groups[:2], probe)


def test_compare_only_with_same_scope_and_budget():
    def score(name, scope, value, step=50000):
        return {
            "model": name,
            "step": step,
            "targets": step * 4,
            "scope": scope,
            "reset": value,
            "four": value,
            "lead4": value,
        }

    control = [score("mse", "monitor", 2), score("mse", "full", 4)]
    candidate = [score("mae", "monitor", 1), score("mae", "full", 4)]
    rows = curves.changes(candidate + control)
    assert [r["reset"] for r in rows] == [-50, 0]
    assert curves.changes([score("mae", "monitor", 2, 0)]) == []
    with pytest.raises(ValueError, match="matched control"):
        curves.changes(candidate + control[:1])
    with pytest.raises(ValueError, match="matched control"):
        curves.changes(control + [score("mae", "monitor", 2, 40000)])
    with pytest.raises(ValueError, match="checkpoint"):
        curves.changes(control + control)


def test_monitor_comparison_uses_validation_not_objective(tmp_path):
    ids = [str(i) for i in range(16)]

    def record(model, value):
        def panel(h):
            return {
                "origins": 256,
                "lead_mse": [value] * h,
                "by_run": [{"sid": sid, "origins": 16, "errors": [[value] * 9] * h} for sid in ids],
            }

        folder = tmp_path / model / "monitor"
        folder.mkdir(parents=True)
        for step in (0, 10000):
            row = {
                "validation": panel(1),
                "four": panel(4),
                "curve": {
                    "scope": "monitor",
                    "step": step,
                    "examples": step * 4,
                    "valid_loss": value,
                    "valid_h4_loss": value,
                    "valid_lead_4": value,
                    "train_loss": 1 / value,
                    "checkpoint_sha256": "a" * 64 if step else None,
                },
            }
            (folder / f"{step:06}.json").write_text(json.dumps(row))

    record(curves.CONTROL, 2)
    record("rmse", 1)
    record("mae", 3)
    record("relative", 2)
    rows = list(curves.short_rows(tmp_path, tmp_path, ids))
    assert [r["lead4_wins"] for r in rows if r["step"]] == [None, 16, 0, 0]
    (tmp_path / "rmse/monitor/000000.json").unlink()
    with pytest.raises(ValueError, match="missing score"):
        list(curves.short_rows(tmp_path, tmp_path, ids))
