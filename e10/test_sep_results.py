"""Reconcile E10-SEP-B decisions and quality checks from the published summaries."""

import csv
from itertools import product

import numpy as np

from . import sep_readout as analysis
from .sep import HERE

PHASE = HERE / "phase"


def table(stem, keys, size):
    with (PHASE / (stem + ".csv")).open() as f:
        rows = list(csv.DictReader(f))
    result = {tuple(r[k] for k in keys.split()): r for r in rows}
    assert len(result) == len(rows) == size
    return result


def test_preference_and_declared_window():
    scores = table("records", "arm window metric region", 144)
    decisions = table("contrasts", "side window metric region term", 240)
    for row in scores.values():
        np.testing.assert_allclose(
            float(row["odd"]), 0.5 * (float(row["k3"]) + float(row["k5"])), atol=2e-7
        )
        np.testing.assert_allclose(float(row["U"]), float(row["odd"]) - float(row["k4"]), atol=2e-7)
    for (side, w, t, z, term), row in decisions.items():
        values = [float(scores[side + "-" + arm, w, t, z][term]) for arm in analysis.SCENARIOS]
        computed = analysis.odd_change(*values, analysis.TOL[t])
        for name, value in computed.items():
            np.testing.assert_allclose(float(row[name]), value, rtol=1e-7, atol=2e-7)
        if term == "U" and w == "late":
            assert bool(computed["decline"]) == (z == "closed" or t == "rate")
        if term == "odd" and w == "late" and z == "closed":
            assert bool(computed["reversed"]) == (t != "rate" or side == "nt")
    assert decisions["nt", "all", "phi", "closed", "U"]["decline"] == "0"
    assert decisions["nt", "early", "ni", "closed", "U"]["decline"] == "0"


def test_regional_means_and_all_four_controls():
    radial = table("radial", "arm window support metric x", 9792)
    contrasts = table("shaping", "window support metric region", 192)
    for w, part, t in product(
        analysis.WINDOWS, ("shell", "interior"), ("G", "low", "mid", "D", "lag", "smooth")
    ):
        values = {}
        for sign, b in product(("nt", "pt"), analysis.SCENARIOS):
            arm = sign + "-" + b
            values[sign, b] = np.array(
                [float(radial[arm, w, part, t, str(x)]["rate"]) for x in range(1, 35)]
            )
        for result in analysis.contrasts(values):
            region = result.pop("region")
            row = contrasts[w, part, t, region]
            for k, value in result.items():
                # Raw origin endpoints can coincide to floating-point precision.
                if k == "outside" and w == "origin":
                    continue
                np.testing.assert_allclose(float(row[k]), value, atol=2e-6, rtol=1e-7)
            if (
                w in ("late", "all")
                and t in ("D", "lag", "smooth")
                and region in ("closed", "open")
            ):
                assert result["A_negative" if region == "closed" else "A_positive"] == 4
                assert (result["B"] < 0) == (region == "closed")
    assert contrasts["early", "shell", "D", "open"]["A_negative"] == "4"
    assert float(contrasts["early", "shell", "D", "open"]["B"]) < 0


def test_health_and_clocks():
    audit = table("audit", "arm", 6)
    health = table("inventories", "arm species", 12)
    for (arm,), row in audit.items():
        assert int(row["outputs"]) == 17
        assert float(row["trace_max"]) < 1e-6 < float(row["opposite_min"])
        assert float(row["max_moment_error"]) < 1e-5 and float(row["potential_error"]) < 0.1
        assert int(row["rhs"]) == 3 * int(row["accepted"]) + 2 * int(row["stage2"]) + int(
            row["stage3"]
        )
        for sp in ("elc", "ion"):
            h = health[arm, sp]
            assert int(h["Tpar_nonpositive_evolved"]) > 0
            for key in ("particles", "kinetic_J"):
                start, end, lo, hi = [
                    float(h[key + "_" + s]) for s in ("start", "end", "min", "max")
                ]
                assert lo <= min(start, end) <= max(start, end) <= hi
                np.testing.assert_allclose(
                    float(h[key + "_change_pct"]), 100 * (end / start - 1), atol=1e-6
                )
