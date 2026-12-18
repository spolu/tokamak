import hashlib
import json
from copy import deepcopy

import numpy as np
import pytest
from numpy.testing import assert_allclose
from test_floor import toy

from e0 import floor, moment9
from e0 import scorecard as sc
from e0.physics import CORE

TRAIN, VALID, GROUPS = sc.cohorts()


def row(sid, i):
    return toy(i) | {"id": sid, "report_hash": hashlib.sha256(sid.encode()).hexdigest()}


@pytest.fixture(scope="module")
def frozen():
    training = {sid: row(sid, i % 4 + 1) for i, sid in enumerate(TRAIN)}
    for i, r in enumerate(training.values()):
        n = r["cell_count"]
        r["total"] = np.full(9, i * n, dtype=float)
        r["squares"] = np.full(9, (i**2 + 4) * n, dtype=float)
    return json.loads(json.dumps(sc.freeze(training), allow_nan=False))


def test_training_support_and_a_only(frozen):
    assert len(TRAIN) == 32 and len(VALID) == 16 and set(TRAIN).isdisjoint(VALID)
    assert [len(g) for g in GROUPS.values()] == [8, 8]
    assert set().union(*GROUPS.values()) == set(VALID)
    assert tuple(frozen["moment9"]["fields"]) == moment9.FIELDS
    assert tuple(frozen["core"]["fields"]) == CORE
    assert_allclose(frozen["moment9"]["std"], 2)
    w = np.arange(32) % 4 + 201
    mean = np.average(np.arange(32), weights=w)
    assert_allclose(frozen["core"]["mean"], mean)
    assert_allclose(
        frozen["core"]["std"], np.sqrt(4 + np.average((np.arange(32) - mean) ** 2, weights=w))
    )
    assert frozen["core"]["cell_count"] == w.sum()
    public = sc.calibration(frozen)
    assert tuple(public["training_ids"]) == TRAIN
    assert public["moment9"]["std"] == frozen["moment9"]["std"]
    assert public["eligible_origins"] == w.sum() - 32 * 8
    assert public["threshold_order"] == ["edge", "separatrix", "SOL"]
    assert not any(h in json.dumps(public) for h in frozen["training_reports"].values())
    rows = {s: row(s, i % 4 + 1) for i, s in enumerate(TRAIN)}
    expected = 3 * np.median([r["Te"][:100].std(axis=(0, 2)) for r in rows.values()], axis=0)
    assert_allclose(frozen["core"]["thresholds"]["Te"], expected)
    for r in rows.values():
        r["Te"][100:] *= 1e5
    assert_allclose(floor.thresholds(rows, train32=True)["Te"], expected)
    with pytest.raises(ValueError, match="training IDs"):
        floor.thresholds(rows | {VALID[0]: rows[TRAIN[0]]}, train32=True)
    with pytest.raises(ValueError, match="training IDs"):
        floor.thresholds(rows)


def test_validation_against_train32(frozen):
    validation = {i: row(i, j + 1) for j, i in enumerate(VALID)}
    # Validation totals must never affect standardization. The two sets of targets differ.
    for r in validation.values():
        r["squares"] *= 1234
        r["m9_squares"] *= 1234
    before = deepcopy(frozen)
    scores = sc.score(validation, frozen)
    assert frozen == before
    record = scores["moment9"]
    p = record["persistence"]
    assert_allclose(p["mse"], 8.5)
    assert_allclose(p["next_frame_loss"], 8.5)
    assert sum(p["origins"].values()) == sum(range(193, 209))
    assert set(record["covariance_check"]) == set(VALID)
    assert max(record["covariance_check"].values()) < 1e-11
    for name, ids in GROUPS.items():
        part = record["groups"][name]
        assert set(part["persistence"]["origins"]) == set(ids)
        expected = [VALID.index(i) + 1 for i in ids]
        assert_allclose(part["persistence"]["next_frame_loss"], np.mean(expected))
        assert_allclose(part["summary"]["edge"]["Te"]["median_p90"], np.quantile(expected, [0.5, 0.9]))
    assert_allclose(record["summary"]["SOL"]["Te"]["median_p90"], [8.5, 14.5])
    assert_allclose(scores["core"]["persistence"]["mse"], 8.5 * 4 / np.square(frozen["core"]["std"]))
    record["summary"]["edge"]["ne_tau_us"].update(n=15, median_p90=None)
    text = sc.table(scores)
    assert "unresolved (15/16)" in text and "train8" not in text
    assert all(name in text for name in GROUPS)
    assert "| **Loss** | **8.5** | **4.5** | **12.5** |" in text
    assert text == sc.table(json.loads(json.dumps(scores, allow_nan=False, sort_keys=True)))


def test_wrong_split_or_evidence(frozen):
    rows = {i: row(i, 1) for i in VALID}
    with pytest.raises(ValueError, match="identities"):
        sc.freeze(rows)
    with pytest.raises(ValueError, match="identities"):
        sc.score({**rows, VALID[0]: rows[VALID[1]]}, frozen)
    with pytest.raises(ValueError, match="identities"):
        sc.score(dict(list(rows.items())[1:]), frozen)
    with pytest.raises(ValueError, match="folders"):
        sc.load(dict.fromkeys([*VALID[:-1], "00008"]), validation=True)
    with pytest.raises(ValueError, match="missing runs"):
        floor.aggregate(rows, ids=VALID + (VALID[0],))
    invalid = deepcopy(frozen)
    invalid["moment9"]["fields"].reverse()
    with pytest.raises(ValueError, match="field order"):
        sc.score(rows, invalid)
    invalid = deepcopy(frozen)
    invalid["moment9"]["thresholds"]["ne"][0] = np.nan
    with pytest.raises(ValueError, match="thresholds"):
        sc.score(rows, invalid)
    invalid = deepcopy(frozen)
    invalid["training_reports"][TRAIN[0]] = rows[VALID[0]]["report_hash"]
    with pytest.raises(ValueError, match="evidence"):
        sc.score(rows, invalid)
    for bad in (0, -1, np.inf, np.nan):
        with pytest.raises(ValueError, match="scale"):
            sc.persistence(rows, {"std": [bad] * 9}, VALID)


def test_no_partial_physics_or_masking(frozen):
    rows = {i: row(i, 2) for i in VALID}
    sid = VALID[0]
    rows[sid]["moment9"][0, 0, 0, 0] = 0
    rows[sid]["m9_nonpositive"][0] = 1
    rec = sc.evaluate({k: floor.moment_run(r) for k, r in rows.items()}, frozen["moment9"])
    assert rec["inconclusive_physics"] == [sid] and "summary" not in rec
    assert set(rec["persistence"]["origins"]) == set(VALID)
    assert rec["persistence"]["influence"][sid]["plane_nonpositive"]["ne"] == 1
    assert rec["persistence"]["next_frame_loss"] == 2
    for name, ids in GROUPS.items():
        assert ("summary" in rec["groups"][name]) == (sid not in ids)
