"""Guard the short E10-SEP-B intervention and shared state clocks."""

from pathlib import Path

import numpy as np
import pytest
from freerun import twins

from . import sep_phase as phase
from .surface_check import load_csv


def test_matched_pair():
    assert len(phase.JOBS) == 4
    assert phase.options(phase.NT) == twins.options(phase.NT)
    assert phase.options(phase.PT) == phase.options(phase.NT).replace("-0.6", "0.6").replace(
        phase.NT, phase.PT
    )
    with pytest.raises(ValueError, match="existing NT"):
        phase.members(phase.NT)
    assert len(set(phase.members(phase.PT))) == 159
    clock = {
        "origin": 505,
        "origin_s": 0.00101,
        "revision": twins.REVISION[:12],
        "targets": list(range(506, 522)),
        "targets_s": list(np.arange(506, 522) * 2e-6),
    }
    assert len(phase.clocks(phase.PT, clock)) == 17
    with pytest.raises(ValueError):
        phase.clocks(phase.PT, {**clock, "origin_s": 0.001011})
    with pytest.raises(ValueError):
        phase.clocks(phase.PT, {**clock, "origin": 470})
    with pytest.raises(ValueError, match="previously completed"):
        phase.run(None, None, phase.NT, clock, "d0", None, None, None, None, None, None)


def test_driver_delta(monkeypatch):
    proto = "\n".join(
        [".aux_profile = bc_shift_func_lo", ".aux_profile = bc_shift_func_up"] * 2
        + [f"fout[0] = -app->r0/app->q0*alpha(r, {s}app->Lz/2.0, 0.0, ctx);" for s in ("-", "")]
    )
    monkeypatch.setattr(twins, "deck", lambda x: x)
    changed = phase.deck(proto)
    assert changed.splitlines()[-2].endswith(" - 0.5*app->Ly;")
    assert changed.splitlines()[-1].endswith(" + 0.5*app->Ly;")
    assert changed.replace(" - 0.5*app->Ly", "").replace(" + 0.5*app->Ly", "") == proto
    with pytest.raises(ValueError):
        phase.deck(proto.replace("-app->Lz", "app->Lz"))


def test_native_cpu_preflight():
    p = Path(__file__).resolve().parents[1] / "results/E10/sep/phase"
    rows = load_csv(p / "operator.csv")
    assert len(rows) == 96 and all(
        float(r[k]) < 1.1e-13 for r in rows for k in ("sign", "permutation", "round_difference")
    )
    faces = load_csv(p / "operator-faces.csv")
    assert len(faces) == 6
    for r in faces:
        assert int(r["below_1e6_inverse"]) == (
            int(r["frames"]) if r["driver"] == "published" else 0
        )
