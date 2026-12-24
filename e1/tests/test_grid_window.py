from types import SimpleNamespace

import numpy as np
import pytest
import torch

from forecast import exports
from freerun import runner
from grid_window import scored_window


@pytest.mark.parametrize("mode,stop", [("warm", 0), ("warm", 7), ("cold", 0), ("cold", 145)])
def test_archive_uses_exact_predicted_clock(mode, stop):
    frame = np.arange(221)
    case = exports.cohort("validation")[0]
    run = SimpleNamespace(
        case=case,
        frame=frame,
        time_s=frame * 2e-6,
        revision=np.where(frame < 125, "one", "two"),
        marker_sha256="pin",
    )
    start = 121 if mode == "warm" else 1
    sl = slice(start, start + stop if stop else None)
    rec = {
        "sid": case.sid,
        "marker": "pin",
        "origin": frame[start - 1],
        "origin_s": run.time_s[start - 1],
        "frame": frame[sl],
        "time_s": run.time_s[sl],
        "standardized": frame[sl, None].astype("f4"),
        "failure": "runaway" if stop else "",
        "failed_lead": stop,
    }
    if mode == "cold":
        rec["revision"] = run.revision[sl]
    out = scored_window(rec, run, mode, 5000)
    assert out["generated"] == len(frame[sl]) and out["optimizer_step"] == 5000
    np.testing.assert_array_equal(out["standardized"][:, 0], frame[sl][-100:])
    np.testing.assert_array_equal(out["revision"], run.revision[sl][-100:])
    with pytest.raises(ValueError, match="clock"):
        scored_window(rec | {"frame": rec["frame"] + 1}, run, mode, 5000)
    with pytest.raises(ValueError, match="clock"):
        scored_window(rec | {"revision": np.full_like(rec["frame"], 0)}, run, mode, 5000)


def test_real_warm_interface_round_trip(monkeypatch, tmp_path):
    case = exports.cohort("validation")[0]
    frame = np.arange(801)
    run = SimpleNamespace(
        case=case,
        frame=frame,
        time_s=frame * 2e-6,
        revision=np.where(frame < 500, "75c25360e3de", "6362e2a19fa5"),
        marker_sha256="pin",
        fields=np.zeros((801, 1), dtype="f4"),
        geometry=np.zeros(1, dtype="f4"),
        controls=np.ones(1, dtype="f4"),
    )
    ident = SimpleNamespace(apply=lambda x, axis: x)
    panel = SimpleNamespace(
        validation=("pin",), scales=SimpleNamespace(fields=ident, geometry=ident, controls=ident)
    )
    model = torch.nn.Linear(1, 1).eval()
    model.endpoint = ("xl-400k", "check")
    predictions = np.arange(100, dtype="f4")[:, None]
    monkeypatch.setattr(runner, "generate", lambda *args: (predictions, ""))
    rec = runner.replay(model, panel, run, lambda: None)
    assert "revision" not in rec
    archive = scored_window(rec, run, "warm", 25000)
    runner.save(tmp_path / "out.npz", archive)
    with np.load(tmp_path / "out.npz", allow_pickle=False) as out:
        np.testing.assert_array_equal(out["revision"], run.revision[-100:])
        np.testing.assert_array_equal(out["standardized"], predictions)
        assert out["origin"] == 700
