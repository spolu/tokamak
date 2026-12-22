import numpy as np
import pytest
from results.E4b import compare


def row(negative, reference, old, new):
    sample = {
        "window": "age",
        "run": "neg" if negative else "pos",
        "site": "edge",
        "kappa": 1.2,
        "delta": -0.15 if negative else 0.15,
        "power_MW": 1,
        "cell": 5,
        "x_cm": -2.166667,
        "metric": "exb_turb",
        "input": np.nan,
        "A": 0.9 * reference,
        "B": reference,
        "original": old,
        "trained": new,
    }
    for key in compare.VIEWS:
        sample[key + "_se"] = 0.05
        sample[key + "_short"] = 0
        sample[key + "_drift"] = 0
    return sample


def test_signed_shape_contrast_and_missing_inputs():
    pos = row(False, 10, 4, 7)
    neg = row(True, 12, 5, 9)
    (pair,) = compare.contrasts([pos, neg])
    assert pair["B"] == pair["trained"] == -2 and pair["original"] == -1
    assert pair["resolved"] == 1
    s = compare.summary([pair], contrast=True)
    assert s["trained_wins"] == s["trained_resolved_sign"] == 1
    assert s["input_support"] == 0 and np.isnan(s["input_median"])
    assert s["trained_error_median"] == 0 and s["paired_delta_error"] == -1
    for bad in ([pos], [neg, neg, pos], [pos, {**neg, "power_MW": 5}]):
        with pytest.raises(ValueError):
            list(compare.contrasts(bad))
    pos["A"] = 14
    assert next(compare.contrasts([pos, neg]))["resolved"] == 0


def test_unmatched_failures_never_improve_paired_score():
    rows = [row(True, 10, 30, 20), row(False, 15, 15, np.nan)]
    s = compare.summary(rows, contrast=False)
    assert (s["total"], s["support"], s["original_defined"], s["trained_defined"]) == (2, 1, 2, 1)
    assert s["original_error_median"] == 20 and s["trained_error_median"] == 10
    missing = compare.summary(rows[1:], contrast=False)
    assert missing["support"] == 0 and np.isnan(missing["original_error_median"])


def test_age_and_last_window_offsets_are_not_interchangeable():
    case = compare.cohort("validation")[0]
    data = {"frame": np.arange(601), "truth_trace": np.ones((601, 3, len(compare.sm.TRACE)))}
    records = {}
    for model in compare.replay.COLD:
        records[model] = {"first": 1, "last": 600, "failure": ""}
        data[model + "_trace"] = np.ones((600, 3, len(compare.sm.TRACE)))
        data[model + "_mid"] = np.zeros((600, 6, 3), int)
        grid = np.zeros((600, 6), int)
        grid[[398, 399, 498, 499, 500, 599], 2] = [1, 2, 4, 8, 16, 32]
        data[model + "_grid"] = grid
    t, g, v = compare.startup(case, data, records, compare.setup.frozen())
    assert len(t) == 3 * 3 * 50 and len(g) == 9
    assert [r["invalid"] for r in v if r["field"] == "Tpar_e"] == [6, 48, 63] * 2
