"""Recovery must start after the last update, with the original samples and weights."""

import hashlib
import json
from dataclasses import replace

import pytest

import m_patch_eval as recover


def test_exact_training_clock_and_sampler():
    sample = {"base": [1, 2], "mixture": [3, 4]}
    draw = {
        "draw_sha256": "a",
        "sampler": hashlib.sha256(json.dumps(sample, sort_keys=True).encode()).hexdigest(),
    }
    identity = {"settings": {"devices": list(range(8))}}
    monitor = {"step": 400000, "training_s": 123}
    state = {
        **monitor,
        "world": 8,
        "run": "m112",
        "scheduler": {"last_epoch": 400000},
        "states": [(1, 2)] * 8,
        "sampler": sample,
        "identity": {"settings": {"devices": tuple(range(8))}},
        "draw_sha256": "a",
    }
    recover.check_state(state, identity, draw, monitor)
    for key, wrong in (
        ("run", "m122"),
        ("world", 4),
        ("step", 390000),
        ("scheduler", {"last_epoch": 399999}),
        ("states", [(1, 2)]),
        ("sampler", {"base": [1, 2]}),
        ("training_s", 124),
        ("draw_sha256", "b"),
        ("identity", {}),
    ):
        with pytest.raises(ValueError):
            recover.check_state(state | {key: wrong}, identity, draw, monitor)


def test_chronology_requires_exact_prior_full_links(tmp_path):
    plan = recover.Panel().schedule("m112")
    for step in range(0, 400001, 10000):
        for full in (False, True):
            if full and (step not in plan.select_at or step == 400000):
                continue
            folder = tmp_path / ("scores" if full else "monitor")
            folder.mkdir(exist_ok=True)
            row = {
                "step": step,
                "scope": "full" if full else "monitor",
                "valid_loss": 1,
                "checkpoint_sha256": str(step),
            }
            (folder / f"{step:06}.json").write_text(json.dumps({"curve": row}))
    assert len(recover.chronology(tmp_path, plan)) == 48
    with pytest.raises(ValueError):
        recover.chronology(tmp_path, replace(plan, batch=4))
    score = tmp_path / "scores/350000.json"
    row = json.loads(score.read_text())
    row["curve"]["checkpoint_sha256"] = "different"
    score.write_text(json.dumps(row))
    with pytest.raises(ValueError):
        recover.chronology(tmp_path, plan)
