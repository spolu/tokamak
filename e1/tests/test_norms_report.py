"""Matched MSE, checkpoint identity, and offline queue accounting for the norm sweep."""

import json

import numpy as np
import pytest
from results.E5.norms import curves, similarity, training
from results.E5.norms.estimate import Timing, estimate


def test_terminal_tables_reproduce_archived_pair_and_missing_support(tmp_path):
    from results.E5.norms import terminal

    pair = terminal.endpoints.ROOT / "short/physics"
    tables = {k: terminal.paired(pair, k, "xxl-1m") for k in terminal.TABLES}
    assert len(tables["power"]) == 21
    assert len(tables["correction"]) == 16
    (tail,) = [r for r in tables["summary"] if r["window"] == "tail"]
    assert tail["radial_support"] == "4" and not tail["flux_relative_l1"]
    rows = list(terminal.shaping(pair, "short"))
    assert len(rows) == 45
    (flux,) = [r for r in rows if (r["window"], r["metric"]) == ("warm", "exb_turb")]
    assert (flux["support"], flux["sign"], flux["control_sign"]) == (24, 15, 16)
    with pytest.raises(ValueError, match="Unknown or duplicate norm"):
        terminal.export([pair], tmp_path / "not-a-norm")


def test_terminal_join_rejects_duplicate_case_and_changed_control(tmp_path):
    from results.E5.norms import terminal

    ref = terminal.reference("correction")
    alt = [r | {"model": "mae"} for r in ref]
    path = tmp_path / "correction.csv"
    terminal.endpoints.write(path, ref + alt[:-1] + [alt[0]])
    with pytest.raises(ValueError, match="Unmatched support"):
        terminal.paired(tmp_path, "correction", "mae")
    ref[0]["mse"] = "0"
    terminal.endpoints.write(path, ref + alt)
    with pytest.raises(ValueError, match="Changed control"):
        terminal.paired(tmp_path, "correction", "mae")


def test_gradient_tail_comparison_uses_matched_update_indices():
    g = np.arange(1, similarity.BLOCK + 1, dtype=float)
    x = np.tile(g, (len(similarity.RUNS), similarity.END // similarity.BLOCK))
    x[1] *= 3
    x[2] = x[2, ::-1]
    x[:, : similarity.BLOCK] = 1e8  # Discarded first block, including warmup.
    ratios, overlap = similarity.tails(x)
    np.testing.assert_allclose(ratios[:, 0], np.quantile(g, [0.99, 0.999]) / np.median(g))
    np.testing.assert_allclose(ratios[:, 0], ratios[:, 1])
    assert overlap[0, 1] == 1 and overlap[0, 2] == 0


def test_replay_uses_actual_norm_terminal_not_reset_selection(tmp_path):
    from results.E5.physics import verify_terminal

    scores = tmp_path / "scores"
    scores.mkdir()
    rows = []
    for i, loss in enumerate([1.0, 1.02, 1.03, 1.04], 1):
        curve = {"scope": "full", "step": 50000 * i, "valid_loss": loss}
        rows.append(curve)
        (scores / f"{curve['step']:06}.json").write_text(json.dumps({"curve": curve}))
    sel = {"terminal": rows[-1], "selected": rows[0], "reason": "early_stop"}
    verify_terminal("mae", tmp_path, sel)
    with pytest.raises(ValueError, match="Wrong norm selection"):
        verify_terminal("mae", tmp_path, {**sel, "terminal": rows[-2]})
    with pytest.raises(ValueError, match="Wrong norm selection"):
        verify_terminal("relative", tmp_path, {**sel, "selected": rows[-1]})
    with pytest.raises(ValueError, match="Changed historical"):
        verify_terminal("xxl-1.6m", tmp_path, sel)
    for i in range(5, 9):
        row = {"scope": "full", "step": 50000 * i, "valid_loss": 0.9}
        (scores / f"{row['step']:06}.json").write_text(json.dumps({"curve": row}))
    with pytest.raises(ValueError, match="Wrong norm selection"):
        verify_terminal(
            "rmse",
            tmp_path,
            {"terminal": row, "selected": {**row, "step": 250000}, "reason": "budget"},
        )


def test_training_and_optimizer_curves_have_matching_support():
    monitors = curves.grid.read(curves.HERE / "training.csv")
    validation = curves.grid.read(curves.HERE / "forecasts.csv")
    logs = curves.grid.read(curves.HERE / "objectives.csv")
    assert [(r["model"], r["targets"]) for r in monitors] == [
        (r["model"], r["targets"]) for r in validation if r["scope"] == "monitor"
    ]
    for name in curves.STYLES:
        steps = [int(r["step"]) for r in monitors if r["model"] == name]
        assert steps == list(range(0, steps[-1] + 1, 10000))
        assert [int(r["step"]) for r in logs if r["model"] == name] == list(
            range(500, steps[-1] + 1, 500)
        )
    for records, key in [(monitors, "train_reset"), (logs, "mean_loss")]:
        assert all(
            int(r["targets"]) == 4 * int(r["step"]) and 0 < float(r[key]) < np.inf for r in records
        )


def test_objective_blocks_are_complete_and_smoothing_is_causal(tmp_path):
    path = tmp_path / "000500.csv"
    rows = ["step,examples,loss"] + [f"{i},{i * 4},{i}" for i in range(1, 501)]
    path.write_text("\n".join(rows))
    assert training.block_mean(path, 500) == 250.5
    path.write_text("\n".join(rows[:-1]))
    with pytest.raises(ValueError, match="objective block"):
        training.block_mean(path, 500)
    np.testing.assert_allclose(training.trailing([1, 2, 3, 10], 3), [np.nan, np.nan, 2, 5])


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
