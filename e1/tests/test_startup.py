from types import SimpleNamespace

import numpy as np
import pytest
import torch

from forecast.exports import cohort
from forecast.stats import Transform
from freerun import inputs, radial, runner, startup
from freerun import startup_metrics as metrics


class Shift(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.step = torch.nn.Parameter(torch.ones(()))
        self.endpoint = startup.MODEL, inputs.endpoints()[startup.MODEL]["sha256"]
        self.calls = []

    def forward(self, history, geo, controls):
        self.calls.append(history.flatten().tolist())
        return history[:, -1] + self.step


def fixture():
    cases = cohort("validation")
    frame = np.arange(510)
    revisions = np.full(len(frame), "75c25360e3de")
    revisions[500:] = "6362e2a19fa5"
    fields = np.zeros((len(frame), 1, 1, 1, 1), dtype=np.float32)
    fields[:51, 0, 0, 0, 0] = frame[:51] / 100
    fields[51:] = np.nan  # No later observations may enter inference.
    run = SimpleNamespace(
        case=cases[0],
        frame=frame,
        time_s=frame * 2e-6,
        revision=revisions,
        fields=fields,
        geometry=np.ones(1),
        controls=np.ones(1),
        marker_sha256="marker",
    )
    t = Transform(np.zeros(1), np.array([10.0]), np.zeros(1, bool))
    scales = SimpleNamespace(fields=t, geometry=t, controls=t)
    return run, SimpleNamespace(scales=scales, validation=("marker",))


@pytest.mark.parametrize(
    "start,frames", [("cold", [0] * 4), ("short", [0, 1, 2, 3]), ("long", [47, 48, 49, 50])]
)
def test_exact_history_and_absolute_clock(start, frames):
    run, panel = fixture()
    model = Shift().eval()
    model.step.data.fill_(0.01)
    record = startup.replay(model, run, panel, start, lambda: None)
    assert record["failure"] == "" and record["failed_lead"] == 0
    assert record["history"].tolist() == frames
    np.testing.assert_allclose(model.calls[0], np.array(frames) / 1000, atol=1e-8)
    assert model.calls[1][:-1] == model.calls[0][1:]
    np.testing.assert_allclose(model.calls[4], record["standardized"][:4].flatten())
    np.testing.assert_array_equal(record["frame"], run.frame[frames[-1] + 1 :])
    assert len(model.calls) == 509 - frames[-1]
    assert record["revision"][-10] == "6362e2a19fa5"


def test_unbroken_age_and_revision():
    r, _ = fixture()
    assert startup.support(r.frame, r.time_s, r.revision) == 509
    with pytest.raises(ValueError):
        startup.support(r.frame[1:], r.time_s[1:], r.revision[1:])
    r.revision[499] = r.revision[-1]
    with pytest.raises(ValueError, match="revision"):
        startup.support(r.frame, r.time_s, r.revision)
    assert len(startup.outputs()) == len(set(startup.outputs())) == 65


@pytest.mark.parametrize("delta,reason", [(51.0, "runaway"), (float("inf"), "nonfinite")])
def test_breach_is_saved_once_and_never_used(delta, reason):
    model = Shift().eval()
    model.step.data.fill_(delta)
    x = torch.zeros(4, 1, 2)
    z, why = startup.evolve(model, x, torch.zeros(1), torch.ones(1), 10, lambda: None)
    assert why == reason and len(z) == len(model.calls) == (2 if delta == 51 else 1)
    assert runner.stop_reason(z[-1]) == reason
    assert not x.any()


def test_repeated_frame_has_no_fluctuation_skewness():
    fields = np.ones((4, 9, 3, 24))
    fields[:, 2:4] = 0
    p = radial.Plane(fields, np.zeros((4, 3, 24)), np.zeros((3, 24)), np.full((3, 24), 1 / 24))
    values = dict(zip(metrics.METRICS, metrics.history_stats(p), strict=True))
    for key in ("ne_skew", "exb_skew", "exb_corr"):
        assert np.isnan(values[key]).all()
    for key in ("ne_rel", "phi_rel", "exb_turb"):
        np.testing.assert_array_equal(values[key], 0)


def test_failed_prefix_cannot_be_scored_as_full_profile():
    record = {
        "start": "cold",
        "origin": 0,
        "frame": np.array([1]),
        "standardized": np.array([np.nan]),
        "failure": "nonfinite",
        "failed_lead": 1,
    }
    out = {}
    g = {"x": np.linspace(0, 0.12, 37), "z": np.linspace(-np.pi, np.pi, 17)}
    summary = metrics.evaluate(record, out, g, None, {})
    assert summary["last"] == 0 and len(out["cold_trace"]) == 0
    assert "cold_values" not in out and "cold_step500" not in out
