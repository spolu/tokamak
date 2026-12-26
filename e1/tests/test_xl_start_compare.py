"""The two factors pair only on the same updates, scope, origin and input policy."""

import json
from dataclasses import asdict

import numpy as np
import pytest
from results.E5.startup import compare

import xl_start as xs
from forecast import exports, startup


def test_factorial_comparisons_respect_measurement_times():
    p = np.ones((3, 16))
    a, b, c, d = compare.LABELS
    scores = {
        (a, "monitor", 0): p,
        (b, "monitor", 0): p,
        (a, "monitor", 10_000): 2 * p,
        (b, "monitor", 10_000): p,
        (c, "monitor", 20_000): p,
        (d, "full", 20_000): p,
        **{(k, "full", 50_000): p * (i + 1) for i, k in enumerate((a, b, c, d))},
    }
    rows = list(compare.comparisons(scores))
    assert len(rows) == 6 and {x["targets"] for x in rows} == {80_000, 400_000}
    (q,) = [x for x in rows if x["scope"] == "monitor"]
    assert q["reset_wins"] == 16 and q["lead4_change"] == -0.5
    assert {(x["baseline"], x["alternative"]) for x in rows if x["scope"] == "full"} == {
        (a, b),
        (a, c),
        (a, d),
        (b, d),
        (c, d),
    }
    for wrong in (p[:, :-1], p * np.nan, -p, p * 0):
        scores[a, "monitor", 10_000] = wrong
        with pytest.raises(ValueError, match="Invalid pair"):
            list(compare.comparisons(scores))


def test_matched_histories_and_sampling_controls(tmp_path):
    draws = tmp_path / "panel/draws.json"
    draws.parent.mkdir()
    ids = list(range(220))
    streams = {}
    for run in xs.RUNS:
        (tmp_path / run).mkdir()
        streams[run] = {
            str(i): {
                "sampler": run.split("-")[-1],
                "interval": i,
                "draw_sha256": str(i),
                "age_bands": [1, 2, 3],
                "unique": i,
                "per_run": [[10, 4]] * len(ids),
            }
            for i in range(10_000, 400_001, 10_000)
        }

    def emit():
        draws.write_text(json.dumps(streams))
        for run in xs.RUNS:
            plan = xs.schedule(run)
            cfg = asdict(plan) | {
                "run": run,
                "devices": xs.DEVICES[run],
                "objective": "relative",
                "world": 2,
                "proofs": {"draws.json": exports.digest(draws)},
                "train_ids": ids,
                "startup": startup.policy(180783, mix=plan.startup_mix),
            }
            data = {
                "revision": compare.PIN,
                "history": plan.history,
                "panel": "train220",
                "settings": cfg,
                "model": {"depth": 6, "width": 544, "variant": "faft-zero"},
            }
            (tmp_path / run / "identity.json").write_text(json.dumps(data))

    emit()
    compare.check_pair(tmp_path, ids)
    streams[compare.D]["20000"]["interval"] = -1
    emit()
    with pytest.raises(ValueError, match="Draw streams"):
        compare.check_pair(tmp_path, ids)
    streams[compare.D]["20000"]["interval"] = 20000
    for run in (compare.B, compare.D):
        streams[run]["400000"]["per_run"][2] = [50, 9]
    emit()
    with pytest.raises(ValueError, match="simulation draws"):
        compare.check_pair(tmp_path, ids)
