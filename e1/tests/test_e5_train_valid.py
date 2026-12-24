"""Paired reset scores for the original 400k and all three E5 schedules."""

import csv

import numpy as np
import pytest
from results.E5.train_valid import ROOT, RUNS, training


def test_matching_support_and_units():
    ids = list(range(220))
    shared = ids[::7]
    errors = np.arange(220 * 9, dtype=float).reshape(220, 9)
    weights = np.arange(1, 10, dtype=float)
    panel = {
        "mse": errors.mean(),
        "origins": 3520,
        "by_run": [{"sid": i, "origins": 16, "errors": [errors[i]]} for i in ids],
    }
    complete, subset = training(panel, ids, shared, weights, False)
    assert complete == (errors * weights).mean()
    assert subset == (errors[shared] * weights).mean()
    with pytest.raises(ValueError):
        training(panel, ids, shared, weights, True)
    with pytest.raises(ValueError):
        training(panel, ids[::-1], shared, weights, False)


def test_published_train_validation_pairs():
    with (ROOT / "vs-xl.csv").open() as f:
        reference = {
            (r["run"], r["scope"], r["targets"]): r["reset"]
            for r in csv.DictReader(f)
            if r["run"] in RUNS
        }
    with (ROOT.parent / "E2d/double/losses.csv").open() as f:
        baseline = {
            (r["scope"], r["examples"]): float(r["train_loss"])
            for r in csv.DictReader(f)
            if r["job"] == "xl" and int(r["examples"])
        }
    full_training = {}
    with (ROOT / "train-valid.csv").open() as f:
        for r in csv.DictReader(f):
            run, scope, n = r["run"], r["scope"], r["targets"]
            assert r["validation"] == reference.pop((run, scope, n))
            if run == "xl-400k":
                assert float(r["train"]) == baseline.pop((scope, n))
                assert r["train32_subset"] == r["train"]
            elif scope == "full" and int(n) < (3200000 if run == "xl-3.2m" else 1600000):
                assert not any(r[k] for k in ("train", "train32_subset", "valid_over_train"))
                continue
            if run != "xl-400k" and scope == "full":
                assert run not in full_training
                full_training[run] = int(n)
                assert float(r["train32_subset"]) > 0
            assert float(r["valid_over_train"]) == pytest.approx(
                float(r["validation"]) / float(r["train"])
            )
    assert not reference and not baseline
    assert full_training == {"xl-1.6m": 1600000, "xxl-1.6m": 1600000, "xl-3.2m": 3200000}
