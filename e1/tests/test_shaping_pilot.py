import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import shaping_pilot as pilot
from forecast import e5_panel


def test_json_identity_round_trip_and_strict_metadata():
    checkpoint = {
        "identity": {
            "static": (("bmag", 1), ("gij", 6)),
            "settings": {"devices": (0, 1, 2, 3), "bf16": True},
            "model": {"grid": (36, 24, 16)},
        },
        "scheduler": {"last_epoch": 400000},
        "step": 400000,
    }
    manifest = json.loads(json.dumps(checkpoint["identity"], sort_keys=True))
    assert manifest != checkpoint["identity"]
    pilot.check_state(checkpoint, manifest)
    for wrong in (
        manifest | {"model": {"grid": [36, 16, 24]}},
        manifest | {"settings": manifest["settings"] | {"bf16": 1}},
        manifest | {"static": list(reversed(manifest["static"]))},
        manifest | {"extra": 0},
    ):
        with pytest.raises(ValueError, match="Terminal identity"):
            pilot.check_state(checkpoint, wrong)
    for change in ({"step": 300000}, {"scheduler": {"last_epoch": 399999}}):
        with pytest.raises(ValueError, match="Terminal identity"):
            pilot.check_state(checkpoint | change, manifest)


def test_training_only_schedule():
    groups = [pilot.training(r) for r in range(8)]
    assert [len(g) for g in groups] == [28] * 4 + [27] * 4
    assert {c for group in groups for c in group} == set(e5_panel.training())
    assert all(c.role == "fit" for group in groups for c in group)
    with pytest.raises(ValueError):
        pilot.training(8)


def test_same_age_clocks_never_match_later_truth():
    assert pilot.windows(520) == {
        "matched": 520,
        "previous": 420,
        "fixed": 1000,
        "fixed_previous": 900,
    }
    assert pilot.windows(1047) == pilot.windows(1000)
    with pytest.raises(ValueError):
        pilot.windows(1048)


def test_budget_uses_slowest_device():
    m = pilot.estimate([4] * 7 + [8], 6200)
    assert m == {"slowest_steps_s": 8, "reserved_s": 6050}
    for t in ([4] * 7, [4] * 8 + [40], [5] * 7 + [float("nan")], [3] * 7 + [20]):
        with pytest.raises(ValueError):
            pilot.estimate(t, 6200)
    with pytest.raises(ValueError):
        pilot.estimate([4] * 7 + [8], 6050)


def test_stopped_prefix_keeps_only_completed_windows(monkeypatch):
    x = np.arange(660, dtype="f4")[:, None, None, None, None]
    z = np.broadcast_to(x, (660, 9, 36, 24, 16))

    def profile(frames, geo):
        return {"ids": frames[:, 0, 0, 0, 0]}

    monkeypatch.setattr(pilot.startup_metrics, "profile", profile)
    monkeypatch.setattr(
        pilot.moment9, "nonpositive", lambda f: np.zeros((len(f), 6, 1, 1, 1), bool)
    )
    scale = SimpleNamespace(mean=np.zeros(9), std=np.ones(9))
    out = pilot.measurements(z, "runaway", scale, {}, 650, lambda: None)
    assert out["valid"] == 659 and out["grid"].shape == (659, 6)
    np.testing.assert_array_equal(out["matched_ids"], np.arange(550, 650))
    np.testing.assert_array_equal(out["previous_ids"], np.arange(450, 550))
    assert "fixed_ids" not in out
    out = pilot.measurements(z, "nonfinite", scale, {}, 660, lambda: None)
    assert "matched_ids" not in out


def test_initial_history_and_known_controls():
    class Model(torch.nn.Module):
        history = 8

        def __init__(self):
            super().__init__()
            self.param = torch.nn.Parameter(torch.ones(1))

        def forward(self, h, g, c):
            assert h[0, :7].count_nonzero() == 0
            assert h[0, 7].eq(1).all() and g.eq(2).all() and c.eq(3).all()
            return h[:, 7]

    s = SimpleNamespace(apply=lambda x, ax: x.astype("f4") - 1)
    raw = (np.full((9, 36, 24, 16), 2), np.full((11, 36, 24, 16), 3), np.full(3, 4))
    z, fail = pilot.rollout(
        Model().eval(), SimpleNamespace(fields=s, geometry=s, controls=s), raw, 1, lambda: None
    )
    assert not fail and np.all(z == 1)
