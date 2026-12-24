"""Paired schedule progress: validation unit is a run, not a pooled origin."""

import numpy as np
import pytest
from results.E5.short import compare


def record(ids, values, *, full=False):
    def measure(horizon, n):
        counts = [n // 16] * 16
        rows = [
            {"sid": sid, "origins": count, "errors": np.full((horizon, 9), val)}
            for sid, count, val in zip(ids, counts, values, strict=True)
        ]
        return {"by_run": rows, "origins": n, "lead_mse": [np.mean(values)] * horizon}

    return {
        "curve": {
            "scope": "full" if full else "monitor",
            "step": 50000,
            "examples": 200000,
            "valid_loss": np.mean(values),
            "valid_h4_loss": np.mean(values),
            "valid_lead_4": np.mean(values),
        },
        "validation": measure(1, 12144 if full else 256),
        "four": measure(4, 12096 if full else 256),
    }


@pytest.mark.parametrize("full", [True, False])
def test_matched_scores_and_strict_wins(full):
    ids = list(range(16))
    a = record(ids, [1.0] * 14 + [2.0, 20.0], full=full)
    b = record(ids, [2.0] * 16, full=full)
    result = compare.paired([a, b], ids, full, 50000)
    for k in compare.METRICS:
        assert result[k] == 2.25
        assert result[k + "_ref"] == 2
        assert result[k + "_wins"] == 14
    with pytest.raises(ValueError):
        compare.paired([a, b], ids, not full, 50000)
    with pytest.raises(ValueError):
        compare.paired([a, b], ids, full, 40000)
    b["validation"]["by_run"][0]["origins"] += 1
    b["validation"]["by_run"][1]["origins"] -= 1
    with pytest.raises(ValueError, match="support"):
        compare.paired([a, b], ids, full, 50000)


def test_published_comparison_matches_e5():
    rows = compare.read(compare.ROOT / "progress.csv")
    anchor = {
        (r["scope"], r["step"]): r
        for r in compare.read(compare.ROOT.parent / "progress.csv")
        if r["run"] == compare.REFERENCE
    }
    assert [int(r["step"]) for r in rows if r["scope"] == "monitor"] == list(
        range(0, int(rows[-1]["step"]) + 1, 10000)
    )
    for row in rows:
        prior = anchor[row["scope"], row["step"]]
        assert int(row["targets"]) == 4 * int(row["step"])
        if row["scope"] == "full":
            assert row["train_ref"] == ""
        for k in compare.METRICS:
            assert float(row[k + "_ref"]) == pytest.approx(float(prior[k]), rel=1e-12)
            assert 0 <= int(row[k + "_wins"]) <= 16
            if row["step"] == "0":
                assert row[k] == row[k + "_ref"] and int(row[k + "_wins"]) == 0
