from types import SimpleNamespace

import numpy as np
import pytest
from results.E4 import free


def test_extra_channel_stop_blocks_whole_forecast():
    frame = np.arange(200)
    t = frame * 2e-6
    run = SimpleNamespace(
        case=SimpleNamespace(sid="00044"),
        marker_sha256="marker",
        frame=frame,
        time_s=t,
        revision=np.full(len(frame), "6362e2a19fa5"),
    )
    z = np.zeros((2, 13, *free.data.GRID), dtype=np.float32)
    z[1, 12] = 101
    rec = {
        "checkpoint": free.MODEL,
        "sha256": "endpoint",
        "marker": run.marker_sha256,
        "sid": run.case.sid,
        "origin": 99,
        "origin_s": t[99],
        "frame": frame[100:102],
        "time_s": t[100:102],
        "standardized": z,
        "failed_lead": 2,
        "failure": "runaway",
    }
    prefix, reason = free.unpack(rec, run, "endpoint")
    assert reason == "runaway" and prefix.shape == (1, 9, *free.data.GRID)
    for wrong in (
        {"sha256": "other"},
        {"time_s": t[101:103]},
        {"marker": "wrong"},
        {"origin": 100},
        {"standardized": z[:, :9]},
        {"failure": "", "failed_lead": 0},
    ):
        with pytest.raises(ValueError):
            free.unpack(rec | wrong, run, "endpoint")
    z[0, 9] = np.nan
    with pytest.raises(ValueError):
        free.unpack(rec, run, "endpoint")
