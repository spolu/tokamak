import hashlib
import json

import pytest

from e0.catalog import TrainingIncrement, capture_row
from e0.expansion import pending
from e0.manifest import PILOT, PIN, digest, runs
from e0.train32 import authorize, increment, validation_runs


def test_disjoint_increment():
    queue = increment()
    ids = {row["id"] for row in queue}
    assert ids == {
        f"{n:05d}"
        for lo, hi in ((36, 40), (56, 60), (72, 76), (84, 88), (140, 148))
        for n in range(lo, hi)
    }
    assert len(queue) == 24 and sum(x["listed_bytes"] for x in queue) == 8_294_928_863_744
    for row in runs():
        sid = row["id"]
        if sid in ids:
            assert capture_row(sid, extension=True) == row
            with pytest.raises(ValueError):
                capture_row(sid)
        elif sid in PILOT:
            assert capture_row(sid) == row
            with pytest.raises(ValueError):
                capture_row(sid, extension=True)
        else:
            with pytest.raises(ValueError):
                capture_row(sid, extension=True)


def test_validation_is_opt_in_and_disjoint():
    selected = {row["id"] for row in validation_runs()}
    assert selected == {
        f"{i:05d}" for lo, hi in [(44, 52), (224, 228), (252, 256)] for i in range(lo, hi)
    }
    for row in runs():
        sid = row["id"]
        if sid in selected:
            assert capture_row(sid, validation=True) == row
        else:
            with pytest.raises(ValueError):
                capture_row(sid, validation=True)
        with pytest.raises(ValueError):
            capture_row(sid, extension=True, validation=True)


def test_later_increments_require_exact_opt_in():
    for row in runs():
        for tier in TrainingIncrement:
            sid = row["id"]
            if row["geometry_first_train_size"] == tier.value:
                assert capture_row(sid, extension=tier) == row
                assert row["geometry_role"] == "fit"
            else:
                with pytest.raises(ValueError):
                    capture_row(sid, extension=tier)
            with pytest.raises(ValueError):
                capture_row(sid, extension=tier, validation=True)
    with pytest.raises(ValueError):
        capture_row("00054", extension=160)


def test_current_training_inventory():
    rows = runs()
    baseline = {r["id"] for r in rows if 0 < r["geometry_first_train_size"] <= 32}
    missing = {"00054", "00111", "00179", "00241"}
    received = {r["id"] for r in rows} - missing
    queue = pending(received, baseline)
    assert len(queue) == 188 and sum(r["listed_bytes"] for r in queue) == 57_337_448_705_536
    assert {r["geometry_role"] for r in queue} == {"fit"}
    assert [r["geometry_first_train_size"] for r in queue] == [64] * 32 + [160] * 93 + [224] * 63
    assert pending(received, baseline | {queue[0]["id"]}) == queue[1:]
    for wrong in (set(), baseline | {"00008"}, baseline | {"00044"}, baseline | missing):
        with pytest.raises(ValueError):
            pending(received, wrong)


def test_pilot_evidence(tmp_path):
    sizes = {"core": 2, "extended": 3, "kinetic": 4}
    pilots = {k: {"report": hashlib.sha256(k.encode()).hexdigest(), "sizes": sizes} for k in PILOT}
    p = tmp_path / "review.json"
    evidence = {
        "manifest": PIN,
        "scores_sha256": "a" * 64,
        "table_sha256": "b" * 64,
        "pilot": pilots,
        "total_bytes": {k: x * 8 for k, x in sizes.items()},
    }
    p.write_text(json.dumps(evidence))
    approved = digest(p)
    assert authorize("00036", p, approved)["id"] == "00036"
    tier = TrainingIncrement.TRAIN160
    assert authorize("00054", p, approved, tier=tier)["id"] == "00054"
    for sid in ("00192", "00036", "00044", "00008", "00241"):
        with pytest.raises(ValueError):
            authorize(sid, p, approved, tier=tier)
    with pytest.raises(ValueError):
        authorize("00054", p, "f" * 64, tier=tier)
    assert authorize("00044", p, approved, validation=True)["geometry_role"] == "select"
    for other in ("00192", "00036", "00008", "00179"):
        with pytest.raises(ValueError):
            authorize(other, p, approved, validation=True)
    with pytest.raises(ValueError, match="Unreviewed"):
        authorize("00044", p, "f" * 64, validation=True)
    for other in ("00192", "00044", "00008", "00179"):
        with pytest.raises(ValueError):
            authorize(other, p, approved)
    evidence["total_bytes"]["core"] = 1
    p.write_text(json.dumps(evidence))
    with pytest.raises(ValueError, match="Unreviewed"):
        authorize("00036", p, approved)
    with pytest.raises(ValueError, match="size ledger"):
        authorize("00036", p, digest(p))
    del pilots["00192"]
    p.write_text(json.dumps(evidence))
    with pytest.raises(ValueError, match="Incomplete"):
        authorize("00036", p, digest(p))
