"""Private comparison invariants, using no simulation payloads."""

import base64

import numpy as np
import pytest
import torch

from eddies.predict import CASES, HISTORY, START, STEPS, infer, predict, require_endpoint, window
from eddies.profiles import PRIVATE, PROFILES, XL, XL_1M, M
from eddies.render import LABELS, arrays, build, combine, encode
from forecast.data import FIELDS, GRID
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


@pytest.mark.parametrize("model", PROFILES.values())
def test_match_schedule_not_just_update_number(model):
    n = model.targets // 4
    settings = {"batch": 4, "updates": n, "warmup": n // 50, "seed": 17}
    architecture = {
        "depth": 6,
        "width": model.width,
        "heads": model.width // 32,
        "grid": GRID,
        "variant": "faft-zero",
    }
    identity = {"settings": settings, "model": architecture, "revision": model.revision}
    state = {"step": n, "identity": identity}
    require_endpoint(state, model)
    for other in PROFILES.values():
        if other != model:
            with pytest.raises(ValueError):
                require_endpoint(state, other)
    # A milestone on a longer training schedule is not the selected endpoint.
    settings.update(updates=2 * n, warmup=2 * n // 50)
    with pytest.raises(ValueError):
        require_endpoint(state, model)


def test_xl_replays_cannot_swap_weights_or_trajectories():
    assert M.folder == PRIVATE and XL.folder == PRIVATE / "xl-400k"
    assert XL_1M.folder == PRIVATE / "xl-1m" and XL_1M.label == "XL · 1M"
    assert XL.width == XL_1M.width
    case = CASES[0]

    class Model:
        replay_endpoint = (XL_1M, "selected")

    for destination, pin in [(XL, "selected"), (XL_1M, "different")]:
        with pytest.raises(ValueError, match="Wrong replay destination"):
            infer(case, Model(), None, None, pin, destination)
    stale = {
        "case": case.sid,
        "checkpoint": "selected",
        "variant": "faft-zero",
        "fields": FIELDS,
        "width": XL.width,
        "targets": XL.targets,
    }
    with pytest.raises(ValueError, match="Wrong run, model or checkpoint"):
        arrays(stale, case, "selected", XL_1M)
    with pytest.raises(ValueError, match="different checkpoints"):
        build(CASES, XL_1M, compare=XL_1M)


def test_comparison_requires_identical_observations_and_clock():
    obs = np.arange(4)
    times = np.arange(4) * 2.0
    a = ([obs, "xl-free", "xl-reset"], times, "same")
    b = ([obs.copy(), "m-free", "m-reset"], times.copy(), "same")
    values, clock = combine(a, b)
    assert values[1:] == ["xl-free", "xl-reset", "m-free", "m-reset"]
    np.testing.assert_array_equal(clock, times)
    for wrong in (
        (b[0], times, "different"),
        (b[0], times + 2, "same"),
        ([obs + 1], times, "same"),
    ):
        with pytest.raises(ValueError, match="Mismatched Gkeyll"):
            combine(a, wrong)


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
