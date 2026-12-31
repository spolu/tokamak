"""No unstated credits for limited or partially declined trajectories."""

import numpy as np
import pytest

from gyrofluid.positive import ledger, score


def record(phase, s=0):
    row = {
        "s": s,
        "phase": phase,
        "accepted": 1,
        "cells": 36 * 24 * 16 * 3,
        "density_bad": 0,
        "density_active_bad": 0,
        "undefined_gram": 0,
        "inner": 0,
        "core": 0,
    }
    row.update(dict.fromkeys(ledger.IMPULSES, 0.0))
    row.update(dict.fromkeys(ledger.MINS, 1.0))
    row.update(
        {"defect": 0.0, "margin_error": 0.0, "alpha": 1.0, "retained": 1.0, "max_radius": 0.0}
    )
    for k in ledger.EVENTS:
        row[k] = 0
        row[k + "_step"] = -1
        row[k + "_cell"] = -1
    return row


def test_weights_and_order():
    rows = []
    for phase in (1, 2, 3):
        q = record(phase)
        q["moved"] = phase
        q["raw30"] = q["abs30"] = phase
        q.update(third=1, third_step=1 if phase == 2 else 2, third_cell=3, alpha=0.3)
        rows.append(q)
        ledger.verify(q, 6, 24, 3)
    counts = ledger.activity([*rows, record(3) | {"accepted": 0, "moved": 500.0}], 3.0)
    assert counts["moved"] == pytest.approx(1.5)
    assert counts["raw30"] == pytest.approx(4.5)
    assert counts["change_step"] == 1 and counts["change_phase"] == 2 and counts["third"] == 3


@pytest.mark.parametrize("factor", [0.99, 0.495, 0.2475, 0.12375])
def test_correction_about_new_state(factor):
    # After pressure adjustment n=1, u=1, T=h=1, so center=(4,1).
    raw = np.tile([1.0, 1.0, -2.0, 1.0, 4.0 + np.sqrt(2.0), 2.0], (8, 1))
    v = raw.copy()
    v[:, 2] = 2.0
    v[:, 4:] = [4.0 + factor, 1.0 + factor / np.sqrt(2.0)]
    assert ledger.contraction(raw, v) == 8
    v[:, 5] = 1.0 - factor / np.sqrt(2.0)
    with pytest.raises(AssertionError):
        ledger.contraction(raw, v)


def test_compatible_heat_flux_is_not_an_intervention():
    a = np.tile([1.0, 0.0, 1.5, 1.0, 0.0, 0.0], (8, 1))
    b = a.copy()
    b[:, 4] = 0.2
    with pytest.raises(ValueError):
        ledger.contraction(a, b)


def test_false_stage_identity():
    for row in (
        {"undefined_gram": 1},
        {"raw_min_n": 0.5},
        {"raw_corner": 1, "raw_corner_step": 0, "raw_corner_cell": 9000},
        {"corner": 1, "corner_step": 0, "corner_cell": 9000},
    ):
        with pytest.raises(ValueError):
            ledger.verify(record(1) | row, 6, 24, 3)


def test_declined_prefix_requires_proposal_and_consistent_cells():
    n = 36 * 16 * 24
    cell = (12 * 16 + 15) * 24
    stop = {
        "species": "elc",
        "stage": 2,
        "reason": "node",
        "x": 12,
        "y": 0,
        "z": 15,
        "node": 4,
        "density": -0.001,
    }
    recs = [record(1, s) | {"accepted": 0, "cells": n} for s in (0, 1)]
    recs.append(record(2) | {"accepted": 0, "cells": cell})
    lines = [
        "PROPOSING 1",
        f"UNRECOVERABLE input 0 {cell}",
        f"STOP 3 2 node 0 {cell * 8 + 4} -.001 0 0 0",
    ]
    ledger.provenance(lines, recs, 24, 3, stop)
    assert stop["cause"] == "input"
    with pytest.raises(ValueError):
        ledger.provenance(["PROPOSING 0", *lines[1:]], recs, 24, 3, stop)
    with pytest.raises(ValueError):
        ledger.provenance(lines, recs[1:], 24, 3, stop)
    with pytest.raises(ValueError):
        ledger.provenance(lines, recs, 24, 3, stop | {"x": 11})


def test_exact_proposal_clock():
    ledger.schedule([0, 1, 5], 49)
    ledger.schedule([0, 1, 5, 50], 50)
    with pytest.raises(ValueError):
        ledger.schedule([0, 1, 5], 50)


def test_trace_gate():
    r = {"screen_pass": 1, "active_pass": 1}
    score.history(r, ledger.activity([record(1)], 2.0) | {"corner": 1})
    assert r["saved_pass"] == r["active_pass"] == 1 and not r["screen_pass"]
    assert not r["marginal_pass"] and not r["fixed_P_pass"]


@pytest.mark.parametrize(
    "tier,keep,marginal", [("mixed", 1, 1), ("energy", 1, 0), ("joint", 1, 0), ("exchange", 0, 0)]
)
def test_conservation_tiers(tier, keep, marginal):
    r = {"screen_pass": 1, "active_pass": 1}
    score.history(r, ledger.activity([record(1)], 2.0) | {tier: 1})
    assert r["screen_pass"] == r["active_pass"] == 1
    assert (r["fixed_P_pass"], r["marginal_pass"], r["untouched_pass"]) == (keep, marginal, 0)


def test_duplicate_ledger_rejected():
    with pytest.raises(ValueError):
        ledger.parse("ACCEPTED s=0 s=1")


def test_mixed_inside_growth_layer_rejected():
    with pytest.raises(ValueError):
        ledger.verify(record(1) | {"mixed": 1, "mixed_step": 0, "mixed_cell": 1}, 4, 24, 3)


def test_unsupported_third_rejected():
    with pytest.raises(ValueError):
        ledger.verify(record(1) | {"third": 1, "third_step": 0, "third_cell": 1}, 4, 24, 3)
