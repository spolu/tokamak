"""Private comparison invariants, using no simulation payloads."""

import base64
import hashlib
import json

import numpy as np
import pytest
import torch
from results.E5.eddy_alignment import alignment

from eddies import render
from eddies.predict import (
    CASES,
    HISTORY,
    START,
    STEPS,
    build_model,
    infer,
    predict,
    require_endpoint,
    require_training,
    window,
)
from eddies.profiles import DEEP, DXL, PRIVATE, PROFILES, XL, XL_1M, XXL, M
from eddies.render import LABELS, arrays, build, combine, encode
from forecast import e5, e5_panel, startup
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
    n = model.targets // model.batch
    settings = {"batch": model.batch, "updates": n, "warmup": n // 50, "seed": 17}
    if model == DEEP:
        settings["objective"] = "relative"
    if model == DXL:
        settings.update(objective="mse", mlp_width=2656)
    architecture = {
        "depth": model.depth,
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
    if model == DEEP:
        with pytest.raises(ValueError):
            require_endpoint(
                {**state, "identity": {**identity, "model": {**architecture, "depth": 6}}}, model
            )
        for wrong in ({"objective": "mse"}, {"batch": 4, "updates": 800_000, "warmup": 16_000}):
            bad = {**identity, "settings": {**settings, **wrong}}
            with pytest.raises(ValueError):
                require_endpoint({"step": bad["settings"]["updates"], "identity": bad}, model)
    if model == DXL:
        for wrong in ({"objective": "relative"}, {"mlp_width": 2944}):
            with pytest.raises(ValueError):
                require_endpoint(
                    {**state, "identity": {**identity, "settings": {**settings, **wrong}}}, DXL
                )
        with pytest.raises(ValueError):
            require_endpoint({**state, "step": 300_000}, DXL)
    # A milestone on a longer training schedule is not the selected endpoint.
    settings.update(updates=2 * n, warmup=2 * n // 50)
    with pytest.raises(ValueError):
        require_endpoint(state, model)


def test_deep_architecture_and_cache_identity():
    assert DEEP.key == "xxl-d12-3.2m" and DEEP.label == "Deep XXL · 3.2M"
    assert DEEP.folder != XXL.folder
    with torch.device("meta"):
        model = build_model(DEEP)
    assert model.variant == "faft-zero" and len(model.blocks) == 12
    assert sum(p.numel() for p in model.parameters()) == DEEP.parameters == 191_632_456


def test_dxl_mse_c8_has_distinct_model_and_history():
    assert DXL.label == "Deep XL MSE C8 · 3.2M"
    assert DXL.key == "dxl-mse-c8-3.2m" and DXL.folder != DEEP.folder
    with torch.device("meta"):
        net = build_model(DXL)
    assert net.history == 8 and len(net.blocks) == 12
    assert net.blocks[0].mlp[0].weight.shape == (2656, 736)
    assert sum(p.numel() for p in net.parameters()) == DXL.parameters == 96_005_032
    with pytest.raises(ValueError, match="same number of input frames"):
        build(CASES, DXL, compare=DEEP)


def test_xxl_uses_train220_scales_and_startup_contract():
    assert XXL.label == "XXL · 1.6M"
    assert XXL.folder == PRIVATE / "xxl-1.6m"
    assert e5.RUNS[XXL.key] == (XXL.size, XXL.targets)
    assert e5.PARAMETERS[XXL.size] == XXL.parameters
    ids = tuple(c.sid for c in e5_panel.training())
    markers = tuple(f"test-{sid}" for sid in ids)
    transforms = {"fields": {"mean": [1.25]}, "geometry": {}, "controls": {}}
    raw = json.dumps({"panel": "train220", "markers": markers, **transforms}, sort_keys=True)
    settings = {
        "train_ids": ids,
        "run": XXL.key,
        "world": 4,
        "startup": startup.policy(180_783),
        "proofs": {"cache/scales.json": hashlib.sha256(raw.encode()).hexdigest()},
    }
    ident = {"panel": "train220", "inputs": markers, "transforms": transforms, "settings": settings}
    state = {"identity": ident, "run": XXL.key, "world": 4}
    require_training(state, XXL)
    deep_settings = {**settings, "run": "xxl-d12-relative-b8", "world": 8}
    deep = {
        "identity": {**ident, "settings": deep_settings},
        "run": deep_settings["run"],
        "world": 8,
    }
    require_training(deep, DEEP)
    dxl_settings = {
        **settings,
        "run": "dxl-mse",
        "objective": "mse",
        "startup_mix": True,
        "history": 8,
        "startup": {
            **settings["startup"],
            "sampling": "uniform_run_then_85pct_all_10pct_first100_5pct_first20",
        },
    }
    dxl = {**state, "run": "dxl-mse", "identity": {**ident, "settings": dxl_settings}}
    require_training(dxl, DXL)
    for wrong in (
        {"run": "dxl-relative"},
        {"history": 4},
        {"startup_mix": False},
        {"startup": settings["startup"]},
    ):
        with pytest.raises(ValueError):
            require_training(
                {**dxl, "identity": {**ident, "settings": {**dxl_settings, **wrong}}}, DXL
            )
    for wrong in (state, {**deep, "world": 4}, {**deep, "run": XXL.key}):
        with pytest.raises(ValueError):
            require_training(wrong, DEEP)
    with pytest.raises(ValueError, match="training panel"):
        require_training(state, XL_1M)
    for wrong in (
        {"panel": "train32"},
        {"inputs": markers[::-1]},
        {"transforms": {**transforms, "fields": {"mean": [2.5]}}},
        {"settings": {**settings, "train_ids": ids[:-1]}},
        {"settings": {**settings, "startup": startup.policy(32)}},
        {"settings": {**settings, "run": "xl-1.6m"}},
    ):
        with pytest.raises(ValueError):
            require_training({**state, "identity": {**ident, **wrong}}, XXL)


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


def test_c8_payload_has_eight_inputs_then_the_same_100_targets(monkeypatch):
    monkeypatch.setattr(render, "GRID", (1, 1, 1))
    frame = np.arange(343, 451)
    obs = np.broadcast_to(frame[:, None, None, None, None], (108, len(FIELDS), 1, 1, 1))
    data = {
        "case": CASES[0].sid,
        "checkpoint": DXL.key,
        "variant": "faft-zero",
        "fields": FIELDS,
        "width": DXL.width,
        "targets": DXL.targets,
        "history": DXL.history,
        "frame": frame,
        "time_s": frame * 2e-6,
        "obs": obs,
        "free": obs[8:],
        "reset": obs[8:],
        "mean": np.zeros(len(FIELDS)),
        "std": np.ones(len(FIELDS)),
    }
    values, times = arrays(data, CASES[0], DXL.key, DXL)
    np.testing.assert_allclose(times, frame * 2)
    raw = np.frombuffer(base64.b64decode(encode(values, 0, 0)), dtype="<f4")
    np.testing.assert_array_equal(raw, np.concatenate((frame, frame[8:], frame[8:])))
    del data["history"]
    with pytest.raises(ValueError, match="Wrong run"):
        arrays(data, CASES[0], DXL.key, DXL)


def test_eddy_alignment_removes_profiles_not_amplitude_or_sign():
    truth = np.arange(24).reshape(2, 3, 4)
    forecast = (
        truth * np.array([1.5, -0.5])[:, None, None] + np.array([10, -800, 70])[None, :, None]
    )
    corr, rms = alignment(truth, forecast)
    np.testing.assert_allclose(corr, [1, -1])
    np.testing.assert_allclose(rms, [1.5, 0.5])
    with pytest.raises(ValueError, match="Undefined"):
        alignment(truth, np.zeros_like(truth))


def test_xxl_and_xl_use_separate_scales_before_comparison(monkeypatch):
    monkeypatch.setattr(render, "GRID", (1, 1, 1))
    frame = np.arange(START - HISTORY + 1, START + STEPS + 1)
    observed = np.full((len(frame), len(FIELDS), 1, 1, 1), 14, dtype=np.float32)

    def clip(profile, mean, std):
        forecast = (observed[HISTORY:] - mean) / std
        data = {
            "case": CASES[0].sid,
            "checkpoint": profile.key,
            "variant": "faft-zero",
            "fields": FIELDS,
            "width": profile.width,
            "targets": profile.targets,
            "frame": frame,
            "time_s": frame * 2e-6,
            "obs": observed,
            "free": forecast,
            "reset": forecast,
            "mean": np.full(len(FIELDS), mean),
            "std": np.full(len(FIELDS), std),
        }
        values, times = arrays(data, CASES[0], profile.key, profile)
        return values, times, "same"

    values, _ = combine(clip(XXL, 10, 2), clip(XL_1M, 2, 4))
    assert len(values) == 5
    for physical in values[1:]:
        np.testing.assert_array_equal(physical, observed[HISTORY:])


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


@pytest.mark.parametrize("count", [HISTORY, DXL.history])
def test_window_retains_history_and_checks_eligibility(count):
    f = np.arange(START - 31, START + STEPS + 1)
    sl = window(f, history=count)
    np.testing.assert_array_equal(f[sl], np.arange(START - count + 1, START + STEPS + 1))
    for i in [0, 7, 32, len(f) - 1]:
        with pytest.raises(ValueError):
            window(np.delete(f, i), history=count)


@pytest.mark.parametrize("count", [HISTORY, DXL.history])
def test_rollout_never_reads_targets_and_reset_only_reads_past(count):
    geo = torch.tensor([2.0])
    ctrl = torch.tensor([1.0])
    frames = torch.arange(count + 9, dtype=torch.float32)[:, None]
    seen = []

    def model(history, geometry, controls):
        assert history.shape == (1, count, 1) and not torch.is_grad_enabled()
        seen.append(history[0].clone())
        return history[:, -1] + geometry + controls

    free, resets = predict(model, frames, geo, ctrl, history=count)
    assert torch.equal(free[:, 0], count + 2 + 3 * torch.arange(9.0))
    assert torch.equal(resets[:, 0], count + 2 + torch.arange(9.0))
    assert torch.equal(seen[count], free[:count])
    assert torch.equal(seen[-1], frames[-count - 1 : -1])
    altered = frames.clone()
    altered[count + 1 :] += 1000
    alt_free, alt_reset = predict(model, altered, geo, ctrl, history=count)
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
