"""Reconcile aggregate-only E9 evidence against published support and comparisons."""

import csv
import json
from pathlib import Path

import numpy as np
import pytest

from .dataset import ORIGINS, ROSTER, TRAIN
from .score import SUBSETS, VALID
from .views import VIEWS

HERE = Path(__file__).resolve().parents[1] / "results/E9"


def table(name):
    with (HERE / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


def key(r):
    return (r["method"], r["target"], r["horizon_us"], r["view"])


def test_published_run_counts_errors_and_pairs():
    # Rebuild pooled errors from one row per run independently of the private predictions.
    runs = {}
    for r in table("runs"):
        by_id = runs.setdefault(key(r), {})
        assert r["run"] not in by_id
        by_id[r["run"]] = float(r["rmse"]) ** 2, float(r["mae"]), float(r["bias"])
    assert len(runs) == 9 * (3 + len(VIEWS) * 2) + 3 * 8
    assert all(set(sids) == {c.sid for c in VALID} for sids in runs.values())
    arrays = {k: np.array([d[c.sid] for c in VALID]) for k, d in runs.items()}
    scores = table("scores")
    assert len(scores) == len(arrays) * (len(SUBSETS) + 1)
    for r in scores:
        if r["subset"] == "nonoverlap":
            assert int(r["origins"]) == 16 * 6
            continue
        idx = SUBSETS[r["subset"]]
        assert int(r["origins"]) == len(idx) * len(ORIGINS)
        mse, mae, bias = arrays[key(r)][idx].mean(0)
        np.testing.assert_allclose(
            [mse, mae, bias],
            [float(r["rmse"]) ** 2, float(r["mae"]), float(r["bias"])],
            atol=5e-8,
            rtol=5e-8,
        )
    for row in table("contrasts"):
        a, b = [arrays[key({**row, "view": row[k]})][:, 0] for k in ("base", "added")]
        assert int(row["wins"]) == sum(b < a)
        for group, idx in SUBSETS.items():
            assert float(row[group]) == pytest.approx(1 - b[idx].mean() / a[idx].mean(), abs=2e-7)
        assert float(row["seed_min"]) <= float(row["all"]) <= float(row["seed_max"])


def test_units_and_event_support():
    d = json.loads((HERE / "diagnostics.json").read_bytes())
    assert list(d["cases"]) == [r.sid for r in ROSTER]
    assert d["full"]["rank"] == TRAIN * 175 and d["full"]["gram_error"] < 1e-8
    local = json.loads((HERE / "local.json").read_bytes())
    assert len(local["inputs"]) == 15 and local["max_abs_reconstruction_error"] < 2e-6
    records = [r for r in table("scores") if r["subset"] == "all" and r["horizon_us"] == "20"]
    for r in records:
        count = {"turbulent": 0, "signed": 241, "heat": 479}[r["target"]]
        assert int(r["reversals"]) == count
        if not count:
            assert not r["reversal_sign"] and int(r["bursts"]) == 159
    for r in table("stale"):
        assert float(r["all"]) == pytest.approx(
            1 - (float(r["current_rmse"]) / float(r["stale_rmse"])) ** 2, abs=2e-8
        )


def test_delay_choices_and_transfer():
    data = table("delays")
    checks = table("direction")
    assert len(checks) == 7 * 2 + 2
    for r in checks:
        selected = {
            int(q["delay_us"]): float(q["mean_r"])
            for q in data
            if (q["panel"], q["field"], q["cell"]) == (r["panel"], r["field"], r["cell"])
        }
        assert len(selected) == 49
        lag = int(r["delay_us"])
        assert selected[lag] == float(r["forward"]) and selected[-lag] == float(r["reverse"])
        assert selected[lag] - selected[-lag] == pytest.approx(float(r["difference"]), abs=2e-9)
        if r["panel"] == "pilot":
            assert max(selected, key=selected.get) == lag
        elif r["panel"] == "validation" and lag > 0:
            assert all(
                float(r[k]) > 0
                for k in [
                    "difference",
                    "alternate_difference",
                    "detrended_difference",
                    "k1.2",
                    "k1.8",
                ]
            )
    warm = table("warm-direction")
    for r in warm:
        if r["field"] != "six_outer":
            continue
        outer = [
            q
            for q in warm
            if q["series"] == r["series"]
            and q["detrend"] == r["detrend"]
            and int(q["delay_us"] or 0) > 0
        ]
        assert len(outer) == 6
        for k in ["forward", "reverse", "difference"]:
            assert np.mean([float(q[k]) for q in outer]) == pytest.approx(float(r[k]), abs=2e-9)


def test_first_transition_gates_and_input_shares():
    report = json.loads((HERE / "faft.json").read_bytes())
    assert report["device_check_max_abs"] < 1e-4
    for h in ("2", "20"):
        entry = report[h]
        for name, position in [("first_DC", (0, 0)), ("head_2_9", (1, 8))]:
            record = entry[name]
            squared = np.array(record["all_rms"]) ** 2
            assert np.unravel_index(squared.argmax(), squared.shape) == position
            assert record["fraction"] == pytest.approx(squared[position] / squared.sum())
        assert entry["x10_relative_fd"] < 0.001
        for name in ["all_energy", "phi_energy"]:
            row = entry[name]
            assert sum(row["cell"]) == pytest.approx(1) and sum(row["lag"]) == pytest.approx(1)
            assert sum(row["cell"][10:15]) == pytest.approx(row["near"])
            assert sum(row["cell"][:7] + row["cell"][18:]) == pytest.approx(row["distant"])
        low, high = entry["phase_control_rms_range"]
        assert low[10] < entry["phi_newest_rms"][10] < high[10]
