"""Production support, scoring, sampler, resume and terminal inventory; no cloud or GPU."""

import hashlib
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from forecast import e5, e5_inputs, e5_panel, e5_probe, e5_run, exports, startup
from freerun import e5_replay


def test_recovery_intervals_reconstruct_the_serial_stream():
    sizes = [51 + j % 3 for j in range(e5_panel.TRAIN)]
    plan = replace(e5.schedule("xl-1.6m"), updates=48, recover_every=24, select_at=(24, 48))
    actual = e5_inputs.serial(sizes, plan)
    expected = startup.census(sizes, plan)
    for k in ("draw_sha256", "padded_unique", "padded_by_target", "unique", "targets_4_to_31"):
        assert expected[k] == actual["48"][k]
    rng = np.random.default_rng(17)
    for step in (24, 48):
        draws = np.array([startup.draw(rng, sizes) for _ in range(24)], dtype="<i8")
        assert hashlib.sha256(draws.tobytes()).hexdigest() == actual[str(step)]["interval"]
        assert actual[str(step)]["sampler"] == expected["sampler"][str(step)]
    assert sum(k for k, _ in actual["48"]["per_run"]) == 192
    with pytest.raises(ValueError, match="lengths"):
        e5_inputs.serial(sizes[:-1], plan)


def test_one_rank_uses_literal_pre_zero_not_a_repeated_first_frame():
    host = object.__new__(e5_probe.Host)
    host.device = torch.device("cpu")
    host.sizes = [6, 8]
    shape = (9, *e5_probe.data.GRID)
    host.frames = torch.arange(1, 15, dtype=torch.float32).view(-1, 1, 1, 1, 1).expand(14, *shape)
    host.buffers = {5: torch.empty(5, *shape)}
    host.geo = host.ctrl = torch.tensor([10, 42])
    e5_probe.check_startup(host, 0, 1, lambda: None)
    for t, want in enumerate([[0, 0, 0, 7], [0, 0, 7, 8], [0, 7, 8, 9], [7, 8, 9, 10]], 1):
        history, geo, ctrl, target = host.batch([1], [t])
        assert history[0, :, 0, 0, 0, 0].tolist() == want and (target == 7 + t).all()
        assert geo.item() == ctrl.item() == 42
    assert host.frames[:, 0, 0, 0, 0].tolist() == list(range(1, 15))


def test_equal_run_reduction_and_coverage():
    cases = exports.cohort("validation")[:3]
    counts = [16, 110, 53]
    rows = [
        {"sid": c.sid, "origins": n, "errors": [[x] * 9]}
        for c, n, x in zip(cases, counts, [1, 2, 9], strict=True)
    ]
    merged = e5_run.ordered([rows[::2], rows[1::2]], cases)
    assert merged == rows
    score = e5_run.collect(merged, [n + 32 for n in counts], 1, True)
    assert score["mse"] == 4 and score["origins"] == 179
    for bad in ([rows, rows[:1]], [rows[:2]], [rows[:2], rows[1:2]]):
        with pytest.raises(ValueError, match="Incomplete"):
            e5_run.ordered(bad, cases)
    with pytest.raises(ValueError, match="coverage"):
        e5_run.collect(rows, [48, 142, 84], 1, True)


def test_immutable_checkpoint_reloads_and_endpoint_inventory(tmp_path):
    p = tmp_path / "recover" / "010000.pt"
    rng = np.random.default_rng(17)
    state = {
        "step": 10000,
        "model": {"a": torch.ones(3)},
        "states": [(torch.get_rng_state(), None)],
        "sampler": rng.bit_generator.state,
    }
    published = []
    h = e5_run.checkpoint(p, state, published.append)
    assert published == [p] and h == exports.digest(p)
    assert torch.load(p, weights_only=True)["sampler"] == state["sampler"]
    with pytest.raises(FileExistsError):
        e5_run.checkpoint(p, state, published.append)
    for name in e5.RUNS:
        keys = list(e5_run.artifacts(name))
        assert len(set(keys)) == len(keys)
        assert sum(k.startswith("updates/") for k in keys) == e5.schedule(name).updates // 500
        early = set(e5_run.artifacts(name, 200000))
        assert (
            early < set(keys) and "recover/200000.pt" in early and "recover/210000.pt" not in early
        )
        assert sum(k.endswith(".npz") for k in early) == 48


def test_cold_replay_receives_only_g0_and_static_conditions(monkeypatch):
    model = torch.nn.Linear(1, 1).eval()
    model.endpoint = ("xl-1.6m", "abc")
    run = SimpleNamespace(
        case=SimpleNamespace(sid="fixture"),
        marker_sha256="marker",
        fields=np.array([[[[[3]]]], [[[[99]]]]], dtype="f4"),
        frame=np.arange(2),
        revision=np.zeros(2),
        time_s=np.arange(2) * 2e-6,
        geometry=np.ones(1, dtype="f4"),
        controls=np.ones(1, dtype="f4"),
    )
    transform = SimpleNamespace(apply=lambda x, axis: x * 2)
    panel = SimpleNamespace(
        scales=SimpleNamespace(fields=transform, geometry=transform, controls=transform)
    )

    def evolve(model, h, g, c, n, guard):
        assert h.flatten().tolist() == [0, 0, 0, 6]
        assert c.item() == g.item() == 2 and n == 1
        return np.ones((1, 1, 1, 1, 1), dtype="f4"), ""

    monkeypatch.setattr(e5_replay.startup, "support", lambda *args: None)
    monkeypatch.setattr(e5_replay.replay, "evolve", evolve)
    rec = e5_replay.cold(model, run, panel, lambda: None)
    assert rec["history"].tolist() == [-1, -1, -1, 0] and rec["frame"].tolist() == [1]
