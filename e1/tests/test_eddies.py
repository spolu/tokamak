"""Private comparison invariants, using no simulation payloads."""

import base64

import numpy as np
import pytest
import torch

from eddies.predict import CASES, HISTORY, START, STEPS, predict, window
from eddies.render import LABELS, encode
from forecast.data import FIELDS
from forecast.exports import cohort


def test_illustrations_are_balanced_validation_only():
    assert len(CASES) == 4
    assert set(CASES) <= set(cohort("validation"))
    assert {(c.kappa, c.delta, c.power) for c in CASES} == {
        (1.2, -0.15, 1.0),
        (1.2, 0.15, 1.0),
        (1.8, -0.60, 1.0),
        (1.8, 0.60, 1.0),
    }
    assert set(LABELS) == set(FIELDS)


def test_window_retains_history_and_checks_eligibility():
    f = np.arange(START - 31, START + STEPS + 1)
    sl = window(f)
    np.testing.assert_array_equal(f[sl], np.arange(START - 3, START + STEPS + 1))
    for i in [0, 7, 32, len(f) - 1]:
        with pytest.raises(ValueError):
            window(np.delete(f, i))


def test_rollout_never_reads_targets_and_reset_only_reads_past():
    geo = torch.tensor([2.0])
    ctrl = torch.tensor([1.0])
    frames = torch.arange(HISTORY + 9, dtype=torch.float32)[:, None]
    seen = []

    def model(history, geometry, controls):
        assert history.shape == (1, 4, 1) and not torch.is_grad_enabled()
        seen.append(history[0].clone())
        return history[:, -1] + geometry + controls

    free, resets = predict(model, frames, geo, ctrl)
    assert torch.equal(free[:, 0], torch.arange(6.0, 33.0, 3.0))
    assert torch.equal(resets[:, 0], torch.arange(6.0, 15.0))
    assert torch.equal(seen[4], free[:4])
    assert torch.equal(seen[-1], frames[-5:-1])
    altered = frames.clone()
    altered[HISTORY + 1 :] += 1000
    alt_free, alt_reset = predict(model, altered, geo, ctrl)
    assert torch.equal(alt_free, free)
    assert torch.equal(alt_reset[:2], resets[:2])
    assert not torch.equal(alt_reset[2:], resets[2:])


def test_invalid_predictions_fail_instead_of_sanitizing():
    with pytest.raises(ValueError, match="Invalid prediction"):
        predict(
            lambda h, g, c: h[:, 0] * float("nan"), torch.ones(6, 1), torch.ones(1), torch.ones(1)
        )


def test_binary_map_order_is_time_then_y_then_x():
    a = np.arange(7 * 3 * 4 * 5 * 2).reshape(7, 3, 4, 5, 2)
    payload = encode([a, a[4:] + 20, a[4:] - 30], 1, 0)
    result = np.frombuffer(base64.b64decode(payload), dtype="<f4").reshape(-1, 5, 4)
    assert len(result) == 13
    assert result[0, 0, 0] == a[0, 1, 0, 0, 0]
    assert result[6, 3, 2] == a[6, 1, 2, 3, 0]
    assert result[7, 1, 2] == a[4, 1, 2, 1, 0] + 20
    assert result[10, 1, 2] == a[4, 1, 2, 1, 0] - 30
