"""Paired restart planning uses timestamp identities, not kinetic frame proximity alone."""

import json

import numpy as np
import pytest

from forecast.data import GRID, REVISIONS
from freerun import paired, setup


def example():
    frames = np.arange(254)
    t = frames * 2e-6
    revision = np.repeat(REVISIONS[-1], len(t))
    kinetic = {
        "species": ["elc", "ion"],
        "frame": frames[::5].tolist(),
        "time_s": t[::5].tolist(),
        "revision": revision[::5].tolist(),
    }
    layout = {
        "cells": [*GRID, 12, 8],
        "basis": "gkhybrid",
        "components": 48,
        "dtype": "<f8",
        "order": 1,
    }
    catalog = {
        "layouts": {s: dict(layout) for s in kinetic["species"]},
        "time_s": {s: {"150": t[150]} for s in kinetic["species"]},
        "frame_revision": {"150": REVISIONS[-1]},
    }
    return frames, t, revision, kinetic, catalog


def test_preceding_checkpoint_and_exact_targets():
    args = example()
    result = paired.align(*args)
    assert result["old_origin"] == 153 and result["origin"] == 150
    assert result["shift_us"] == pytest.approx(6)
    assert result["observations"] == [147, 148, 149, 150]
    assert result["targets"] == list(range(151, 251))
    assert result["targets_s"] == args[1][151:251].tolist()
    exact = paired.align(*(a[:251] for a in args[:3]), *args[3:])
    assert exact["shift_us"] == 0


@pytest.mark.parametrize("bad", ["clock", "species", "layout", "early", "revision", "gap"])
def test_reject_wrong_state_or_shifted_support(bad):
    f, t, r, k, c = example()
    if bad == "clock":
        k["time_s"][30] += 1e-12
    elif bad == "species":
        c["time_s"]["ion"]["150"] += 1e-11
    elif bad == "layout":
        c["layouts"]["elc"]["components"] = 1
    elif bad == "early":
        for name in ("frame", "time_s", "revision"):
            k[name].pop(30)
    elif bad == "revision":
        r[52] = REVISIONS[0]  # Outside original A/B but inside shifted A/B.
    elif bad == "gap":
        f, t, r = [np.delete(x, 52) for x in (f, t, r)]
    with pytest.raises(ValueError):
        paired.align(f, t, r, k, c)


def test_published_restart_scope_and_budget():
    plan = json.loads((setup.ROOT / "results/E3/paired-restarts.json").read_bytes())
    assert plan["full"] == paired.estimate(16, 100)
    assert plan["full"]["branches"] == 32 and plan["full"]["compute_eur"] > paired.BUDGET
    assert plan["shift_frames"] == {"0": 1, "1": 3, "2": 6, "3": 4, "4": 2}
    assert plan["new_model_trajectories"] == 210
    assert plan["native_coefficients_bytes"] == 16307453952
    assert paired.estimate(16, 4)["gpu_hours"] == paired.estimate(4, 16)["gpu_hours"]
    with pytest.raises(ValueError):
        paired.estimate(17, 1)
