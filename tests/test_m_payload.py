"""Check M target indexing, frozen moments, and actual optimizer weighting."""

from pathlib import Path

import numpy as np
import pytest
import torch

from tokop.data.manufactured import STATS, fixture


@pytest.fixture
def payload(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import m_payload

    return m_payload


def test_label_reuse_is_per_shot_not_by_timestamp(payload, monkeypatch):
    ref = {"r": np.arange(65), "z": np.arange(65)}
    monkeypatch.setattr(payload.audit, "load_checked", lambda sid, _: (sid, None))
    monkeypatch.setattr(payload.audit, "sensors", lambda d, a, r, t: (np.full((len(t), 115), d), []))
    monkeypatch.setattr(
        payload.audit, "equilibrium", lambda d, *_: {"time": np.arange(10) * 0.005, "sid": d}
    )

    def reference(eq, j):
        return (
            np.full((65, 65), eq["sid"] + j),
            np.array([0.8, 0, 0.1]),
            np.array([[4, 4], [4, 32], [32, 32], [32, 4]]),
        )

    monkeypatch.setattr(payload.audit, "reference", reference)
    d, bad = payload.prepare(
        np.array([1, 1, 2]), np.array([[0.045, 0.045], [0.05, 0.05], [0.045, 0.045]]), {}, ref
    )
    assert len(d["field"]) == 21 and bad == {"missing_grid": 1}
    idx = d["map_index"]
    assert np.array_equal(idx[0, 1:], idx[1, :-1])
    assert not set(idx[0]) & set(idx[2])
    assert np.isnan(d["field"][idx[1, -1]]).all()
    np.testing.assert_array_equal(d["field"][idx[2, 0]], 2)
    assert np.max(abs(d["contour"][1:])) <= 1


def test_reject_segment_shift_and_wrong_origin(payload):
    import m_batches as b

    w = fixture(4)
    w.actuator_t = w.actuator_t.copy()
    history = np.repeat(w.profile_x[:, None], 10, axis=1)
    sensors = np.ones((4, 10, 115))
    stats = {
        "sensor_mean": np.zeros(115),
        "sensor_std": np.ones(115),
        "sensor_use": np.arange(115) != 70,
    }
    args = (w, history, sensors, STATS, stats, "cpu")
    batch = b.prepare(*args)
    assert batch.sensors[:, :, 70].isnan().all()
    w.actuator_t[:, 19] = 0.005
    with pytest.raises(ValueError, match="segments"):
        b.prepare(*args)
    history[:, -1] = np.nan
    with pytest.raises(AssertionError):
        b.prepare(*args)


def test_one_accumulated_step(payload):
    import m_batches as b
    import m_model
    import m_objective
    import m_smoke

    torch.manual_seed(29)
    w = fixture(4)
    w.actuator_t = w.actuator_t.copy()
    history = np.repeat(w.profile_x[:, None], 10, axis=1)
    sensors = np.ones((4, 10, 115))
    stats = {"sensor_mean": np.zeros(115), "sensor_std": np.ones(115), "sensor_use": np.ones(115, bool)}
    inputs = b.prepare(w, history, sensors, STATS, stats, "cpu")
    field = torch.randn(2, 65, 65)
    geometry = torch.randn(2, 3)
    contour = torch.zeros(2, 32, 2)
    for x in field, geometry, contour:
        x[0] = float("nan")
    data = b.Dataset(
        inputs, torch.randn(4, 10, 120, 2), torch.arange(40).view(4, 10) % 2, field, geometry, contour
    )
    obj = m_objective.Objective(
        torch.randn(256, 4225) / 65, torch.zeros(259), torch.ones(259), torch.ones(3), torch.ones(2)
    )
    panel = m_objective.evictions(4, 17, 1, "cpu")
    runs = []
    for micro in (4, 2):
        torch.manual_seed(17)
        model = m_model.Maximal("C", "PF")
        opt = torch.optim.SGD(model.parameters(), lr=0.01)
        parts, norm = m_smoke.step(model, opt, data, torch.arange(4), panel, obj, micro=micro)
        m_smoke.invariants(model, inputs)
        runs.append((parts, norm, torch.nn.utils.parameters_to_vector(model.parameters())))
    for a, c in zip(*runs, strict=True):
        torch.testing.assert_close(a, c, rtol=2e-5, atol=2e-6)
