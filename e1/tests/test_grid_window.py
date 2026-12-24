import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import grid_path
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


@pytest.mark.parametrize("mode,stop", [("warm", 0), ("warm", 6), ("cold", 0), ("cold", 132)])
def test_launch_archives_native_clock_and_full_generated_count(mode, stop, monkeypatch, tmp_path):
    """Use the production launch and writer with a single synthetic CPU trajectory."""
    monkeypatch.chdir(tmp_path)
    case = exports.cohort("validation")[0]
    frame = np.arange(801)
    run = SimpleNamespace(
        case=case,
        frame=frame,
        time_s=frame * 2e-6,
        revision=np.where(frame < 500, "75c25360e3de", "6362e2a19fa5"),
        marker_sha256="marker",
    )
    start = len(frame) - 100 if mode == "warm" else 1
    sl = slice(start, start + stop if stop else None)
    rec = {
        "sid": case.sid,
        "marker": "marker",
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
    name = "xxl-1.6m"
    entry = {"model": name, "step": 10000, "sha256": "test"}
    (tmp_path / "grid.json").write_text(
        json.dumps({"identities": {name: {}}, "weights": {"m2_01": entry}})
    )
    folder = tmp_path / "inputs" / case.prefix / "core"
    folder.mkdir(parents=True)
    np.savez(folder / "geometry.npz", dummy=1)
    monkeypatch.setattr(
        grid_path,
        "torch",
        SimpleNamespace(
            cuda=SimpleNamespace(device_count=lambda: 1),
            set_num_threads=lambda n: None,
            set_float32_matmul_precision=lambda s: None,
            backends=SimpleNamespace(
                cuda=SimpleNamespace(matmul=SimpleNamespace()), cudnn=SimpleNamespace()
            ),
        ),
    )
    monkeypatch.setattr(grid_path, "order", lambda: {"m2_01": (name, 10000)})
    monkeypatch.setattr(exports, "cohort", lambda panel: (case,))
    monkeypatch.setattr(grid_path.data, "load", lambda *args: run)
    model = SimpleNamespace(to=lambda device: None)
    panel = SimpleNamespace(scales=SimpleNamespace(fields=None))
    monkeypatch.setattr(grid_path, "restore", lambda *args: (model, panel))
    monkeypatch.setattr(runner, "replay", lambda *args: rec)
    monkeypatch.setattr(grid_path.e5_replay, "cold", lambda *args: rec)
    monkeypatch.setattr(grid_path, "physical", lambda x, scale: x)
    monkeypatch.setattr(grid_path, "metrics", lambda x, *args, **kwargs: {"scored": len(x)})
    published = []
    dest = tmp_path / "out"
    grid_path.launch(
        mode,
        0,
        1 if mode == "warm" else 2,
        dest,
        lambda: None,
        published.append,
        lambda *args: None,
    )
    assert published == [f"m2_01/{case.sid}.npz", "m2_01/scores.json"]
    (row,) = json.loads((dest / published[1]).read_bytes())["rows"]
    assert row["generated"] == len(frame[sl])
    assert row.get("scored") == (None if stop else 100)
    with np.load(dest / published[0], allow_pickle=False) as archive:
        np.testing.assert_array_equal(archive["revision"], run.revision[sl][-100:])
        np.testing.assert_array_equal(archive["standardized"][:, 0], frame[sl][-100:])
        assert archive["optimizer_step"] == 10000 and archive["generated"] == row["generated"]
