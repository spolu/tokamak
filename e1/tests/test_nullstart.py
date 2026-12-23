"""E4b checks: padded training and cold autoregression are different operations."""

import json
from dataclasses import replace

import numpy as np
import pytest
import torch
from test_fit import synthetic

from forecast import big, panels, training
from forecast.model import AxialT
from forecast.stats import fit
from nullstart import fit as ns
from nullstart import replay


def training_panel():
    rng = np.random.default_rng(42)
    runs = []
    for i, run in enumerate(synthetic("train32")):
        t = np.arange(53 + i % 4)
        x = rng.normal(3, 0.3, (len(t), 9, 2, 2, 2)).astype("f4")
        runs.append(replace(run, frame=t, fields=x, time_s=t * 2e-6, revision=t >= 40))
    return panels.Panel(
        runs,
        "train32",
        fit(runs, "train32"),
        "cpu",
        monitor=2,
        history=4,
        support_history=32,
        sample_group=4,
    )


def test_padding_only_before_start_and_no_run_wraparound():
    p = training_panel()
    u = ns.NullTraining(p)
    before = p.frames.clone()
    for i in (0, 1, 31):
        history, geo, controls, y = u.batch([i] * 4, [1, 2, 3, 4])
        expected = p.scales.fields.apply(p.runs[i].fields, 1)
        for k in range(4):
            assert not history[k, : 3 - k].count_nonzero()
            np.testing.assert_array_equal(history[k, 3 - k :], expected[: k + 1])
            np.testing.assert_array_equal(y[k, 0], expected[k + 1])
            torch.testing.assert_close(geo[k], p.geo[i])
            torch.testing.assert_close(controls[k], p.controls[i])
        torch.testing.assert_close(history[0], replay.initial(torch.from_numpy(expected[0])))
    torch.testing.assert_close(p.frames, before)
    for ids, t in [([1], [0]), ([0], [53]), ([-1], [1]), ([32], [1])]:
        with pytest.raises(ValueError):
            u.batch(ids, t)
    with pytest.raises(ValueError):
        ns.lengths([np.array([0, 1, 3, 4, 5])])
    with pytest.raises(ValueError):
        ns.lengths([np.arange(1, 7)])


def test_sampler_includes_all_targets_and_keeps_old_score_support():
    torch.set_num_threads(1)
    p = training_panel()
    u = ns.NullTraining(p)
    rng = np.random.default_rng(17)
    ref = np.random.default_rng(17)
    for _ in range(100):
        ids = ref.integers(32, size=4)
        t = [ref.choice(np.arange(1, len(p.runs[i].frame))) for i in ids]
        torch.testing.assert_close(u.sample(rng, 4), u.batch(ids.tolist(), t))
    assert u.measure.__self__ is p and u.four_scores.__self__ is p
    for i, row in enumerate(p.support(1)):
        assert row[0] == u.start[i] + 31 and row[-1] == u.start[i] + u.sizes[i] - 2
    with pytest.raises(ValueError):
        u.sample(rng, 4, horizon=4)
    with pytest.raises(ValueError):
        u.sample(rng, 8)
    model = AxialT(grid=(2, 2, 2), width=12, depth=1, heads=3, history=4)
    batch = u.batch([0, 1, 2, 3], [1, 2, 3, 4])
    loss, norm = training.update(model, torch.optim.AdamW(model.parameters()), batch)
    assert np.isfinite(loss) and norm > 0
    assert (
        ns.identity(model, p.scales, revision="trial", settings={})["settings"]["startup"]
        == ns.POLICY
    )


def test_free_feedback_evicts_zeros_then_initial_observation(monkeypatch):
    class Model(torch.nn.Module):
        def forward(self, history, geometry, controls):
            seen.append(history[0, :, 0, 0, 0, 0].tolist())
            return history[:, -1] + 1

    monkeypatch.setattr(replay.startup, "LIMIT", 4)
    seen = []
    frame = torch.ones(9, 1, 1, 1)
    z, reason = replay.evolve(Model().eval(), replay.initial(frame), frame, frame, 7, lambda: None)
    assert not reason
    assert seen[:5] == [[0, 0, 0, 1], [0, 0, 1, 2], [0, 1, 2, 3], [1, 2, 3, 4], [2, 3, 4, 5]]
    np.testing.assert_array_equal(z[:, 0, 0, 0, 0], np.arange(2, 9))
    with pytest.raises(ValueError):
        replay.initial(frame.double())


def test_launch_disables_tf32_before_loading_inputs(monkeypatch, tmp_path):
    class Backend:
        allow_tf32 = True

    matmul, cudnn = Backend(), Backend()
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.backends.cuda, "matmul", matmul)
    monkeypatch.setattr(torch.backends, "cudnn", cudnn)

    def verify():
        assert not matmul.allow_tf32 and not cudnn.allow_tf32
        raise RuntimeError("Reached input verification")

    monkeypatch.setattr(replay.setup, "frozen", verify)
    with pytest.raises(RuntimeError, match="Reached input verification"):
        replay.launch(tmp_path, tmp_path, tmp_path, "test", None, lambda: None)


def test_bounded_null_start_artifacts_and_census():
    assert ns.PLAN == big.schedule(targets=400000)
    names = tuple(replay.artifacts())
    assert len(set(names)) == len(names) == 355
    assert "recover/100000.pt" in names and "comparison.json" in names
    assert sum(k.endswith(".npz") for k in names) == 64
    counts = ns.census([5, 6])
    assert counts["unique"] == 9 and counts["padded_unique"] == 6
    assert sum(counts["padded_by_target"]) + counts["targets_4_to_31"] == 400000
    json.dumps(counts, allow_nan=False)
