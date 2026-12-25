import json
from dataclasses import asdict

import numpy as np
import pytest
from results.E5 import physics
from results.E5.batch.compare import PIN, check_pair, comparisons

import xl_batch
from forecast import exports


def test_input_contract_checks_both_exposures_and_exact_lrs(tmp_path):
    panel = tmp_path / "panel"
    panel.mkdir()
    ids = list(range(220))
    streams = {}
    for run in xl_batch.RUNS:
        plan = xl_batch.schedule(run)
        streams[run] = {
            str(i): {
                "sampler": str(i * plan.batch),
                "per_run": ids,
                "unique": i * plan.batch,
                "padded_by_target": [1, 2, 3],
                "padded_unique": 6,
                "targets_4_to_31": 9,
            }
            for i in range(10_000, 400_001, 10_000)
        }
    draw = panel / "draws.json"
    draw.write_text(json.dumps(streams))
    for run in xl_batch.RUNS:
        folder = tmp_path / run
        folder.mkdir()
        settings = asdict(xl_batch.schedule(run)) | {
            "run": run,
            "train_ids": ids,
            "devices": xl_batch.DEVICES[run],
            "objective": "relative",
            "world": 4,
            "proofs": {"draws.json": exports.digest(draw)},
        }
        identity = {
            "revision": PIN,
            "settings": settings,
            "panel": "train220",
            "model": {"depth": 6, "width": 544, "variant": "faft-zero"},
        }
        (folder / "identity.json").write_text(json.dumps(identity))
    check_pair(tmp_path, ids)
    settings["peak_lr"] = 3e-4
    (folder / "identity.json").write_text(json.dumps(identity))
    with pytest.raises(ValueError, match="peak_lr"):
        check_pair(tmp_path, ids)


@pytest.mark.parametrize("run", xl_batch.RUNS)
def test_physics_checks_actual_terminal_even_when_minimum_is_earlier(run, tmp_path):
    plan = xl_batch.schedule(run)
    assert physics.schedule(run) == plan
    folder = tmp_path / "scores"
    folder.mkdir()
    rows = []
    for i, t in enumerate(plan.select_at):
        row = {"step": t, "scope": "full", "valid_loss": 1 / (i + 1) if i < 7 else 0.15}
        (folder / f"{t:06}.json").write_text(json.dumps({"curve": row}))
        rows.append(row)
    selection = {"selected": rows[-2], "terminal": rows[-1], "reason": "budget"}
    physics.verify_terminal(run, tmp_path, selection)
    with pytest.raises(ValueError):
        physics.verify_terminal(run, tmp_path, selection | {"terminal": rows[-2]})


def test_match_independent_clocks_not_evaluation_scopes():
    equal = np.ones((3, 16))
    scores = {
        (4, "monitor", 0): equal,
        (8, "monitor", 0): equal,
        (4, "monitor", 50_000): equal * 2,
        (4, "monitor", 100_000): equal * 0.5,
        (8, "monitor", 50_000): equal,
        (4, "full", 100_000): equal * 8,
        (8, "full", 100_000): equal * 4,
        (8, "full", 150_000): equal,
    }
    rows = list(comparisons(scores))
    assert len(rows) == 3
    (direct,) = [r for r in rows if r["scope"] == "full"]
    assert direct["clock"] == "updates" and direct["step_b4"] == direct["step_b8"] == 100_000
    (by_step,) = [r for r in rows if r["scope"] == "monitor" and r["clock"] == "updates"]
    (by_count,) = [r for r in rows if r["clock"] == "targets"]
    assert by_step["reset_wins_b8"] == 16 and by_step["reset_change"] == -0.5
    assert by_count["step_b4"] == 2 * by_count["step_b8"] == 100_000
    assert by_count["lead4_wins_b8"] == 0 and by_count["lead4_change"] == 1


def test_equal_run_means_not_mean_of_ratios_and_no_partial_support():
    a = np.ones((3, 16))
    b = a.copy()
    b[:, -1] = 4
    a[:, -1] = 9
    rows = {(4, "full", 50_000): a, (8, "full", 50_000): b}
    (result,) = comparisons(rows)
    assert result["four_wins_b8"] == 1
    assert result["four_change"] == pytest.approx(19 / 24 - 1)
    for wrong in (a[:, :-1], a * np.nan, -a, a * 0):
        rows[4, "full", 50_000] = wrong
        with pytest.raises(ValueError):
            list(comparisons(rows))
