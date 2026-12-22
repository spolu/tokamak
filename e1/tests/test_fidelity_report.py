"""The public E3 decision must be recoverable from the published aggregates."""

import csv
from collections import Counter

import numpy as np
from results.E3 import fidelity as f
from results.E3.positivity import classify


def rows(name):
    with (f.OUT / (name + ".csv")).open() as stream:
        return list(csv.DictReader(stream))


def test_frozen_selection_and_support():
    decision = f.read(f.OUT / "selection.json")
    summary = {r["checkpoint"]: r for r in rows("screen")}
    valid = rows("validity")
    power = rows("power")
    names = f.inputs.endpoints().keys()
    ids = {c.sid for c in f.cohort("validation")}
    assert summary.keys() == names == decision["results"].keys()
    assert len(valid) == 224
    assert sum(int(r["grid_fail"]) for r in valid) == 211
    assert sum(int(r["plane_fail"]) for r in valid) == 81
    assert sum(int(r["physical_pair"]) for r in valid) == 211
    assert sum(int(r["grid_fail_Tpar_e"]) for r in valid) == 193
    for name in names:
        s = summary[name]
        v = [r for r in valid if r["checkpoint"] == name]
        assert {r["run"] for r in v} == ids
        for k, column in [
            ("grid_fail", "grid_fail"),
            ("plane_fail", "plane_fail"),
            ("physical_pair", "physical_pairs"),
        ]:
            assert sum(int(r[k]) for r in v) == int(s[column])
        assert int(s["stable"]) == sum(not r["failures"] for r in v) < 16
        assert float(s["reset"]) < float(s["persistence"])
        tests = [
            r
            for r in power
            if r["checkpoint"] == name and r["group"] == "all" and r["metric"] in f.rules.POWER
        ]
        assert len(tests) == 21
        assert sum(bool(r["within_tolerance"]) for r in tests) == int(s["power_resolved"])
        assert sum(r["within_tolerance"] == "1" for r in tests) == int(s["power_within"])
        assert decision["results"][name] == {
            "eligible": False,
            "reasons": ["stability"],
            "score": None,
        }
    assert decision["rank"] == decision["finalists"] == []
    assert not decision["needs_cross_validation"]


def test_positivity_decomposition_and_radial_counts():
    def x(v):
        return np.array(v)[None, :, None, None]

    split = classify(x([1, 1, 1, 0, 1]), x([0, 2, 1, 1, 0]), x([0, 3, 1, -3, 1]))
    np.testing.assert_array_equal(split, [[1, 0, 0, 0, 0], [0, 1, 1, 0, 0]])
    totals = {
        (r["checkpoint"], int(r["index"])): int(r["Tpar_e"])
        for r in rows("invalid_support") + rows("gkeyll_support")
        if r["axis"] == "cell"
    }
    assert len(totals) == 16 * 36
    for r in rows("positivity"):
        count = int(r["nonpositive_M2par"]) + int(r["positive_M2par"])
        assert totals.pop((r["checkpoint"], int(r["cell"]))) == count
    assert not totals


def test_published_physics_and_horizon_coverage():
    groups = dict(f.groups())
    models = list(f.inputs.endpoints())
    for key, n, names in [
        ("physics", 173, [f.GKEYLL, *models]),
        ("transport", 12, [f.GKEYLL, *models]),
        ("modes", 9, [f.GKEYLL, *models]),
        ("horizon", 72, models),
        ("radial", 288, models),
        ("crossings", 9, models),
    ]:
        table = rows(key)
        counts = Counter((r["group"], r["checkpoint"]) for r in table)
        assert counts == {(g, m): n for g in groups for m in names}
        assert all(int(r["runs"]) == len(groups[r["group"]]) for r in table)
    for r in rows("physics"):
        if r["n"] != r["runs"]:
            assert not r["median"] and not r["p90"] and not r["ratio"]
            assert r["inconclusive"] == "1"
        if r["ratio"]:
            np.testing.assert_allclose(
                float(r["ratio"]), float(r["median"]) / float(r["ab_median"]), rtol=2e-9
            )
    for r in rows("crossings"):
        assert r["crossed"] == r["runs"] and r["median_us"]


def test_compact_protocol_cells():
    protocol = (f.HERE.parents[1] / "PROTOCOL.md").read_text()
    section = protocol.split("#### Statistical fidelity scorecard")[1].split("### E3B")[0]
    lines = [line for line in section.splitlines() if line.startswith("| ") and "<br>" in line]
    assert len(lines) == len(f.METRICS)
    lookup = {
        (r["checkpoint"], r["site"], r["metric"]): r for r in rows("physics") if r["group"] == "all"
    }
    for line, (metric, factor) in zip(lines, f.METRICS, strict=True):
        for text, name in zip(line.split(" | ")[1:], f.COMPACT, strict=True):
            for site, part in zip(f.SITES, text.removesuffix(" |").split("<br>"), strict=True):
                row = lookup[name, site, metric]
                if not row["median"]:
                    assert part == f"— ({row['n']}/16)"
                    continue
                assert ("†" in part) == (int(row["sampling"]) > 0)
                assert ("‡" in part) == (int(row["drift"]) > 0)
                got = [float(x) for x in part.rstrip("†‡").split(" / ")]
                expected = [float(row[k]) * factor for k in ("median", "p90")]
                np.testing.assert_allclose(got, expected, rtol=5e-4, atol=0)
