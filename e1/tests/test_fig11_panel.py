"""Reconcile the published radial figures without private fields, inference or plotting."""

import csv

import numpy as np
import pytest
from results.E3.fig11 import HERE, INTERIOR, SITES

from forecast.exports import cohort


def records(folder, name):
    with (folder / name).open() as stream:
        return list(csv.DictReader(stream))


def test_fig11_power_slices_and_particle_flux_identity():
    anchors = records(HERE, "fig11.csv")
    for power in (0.1, 0.5, 1.0, 5.0):
        dest = HERE if power == 1 else HERE / "profiles" / f"{power:g}MW"
        rows = [r for r in records(dest, "fig11.csv") if float(r["power_MW"]) == power]
        if power != 1:
            assert [r for r in rows if r["site"]] == [
                r for r in anchors if float(r["power_MW"]) == power
            ]
        values = {}
        for r in rows:
            by_metric = values.setdefault((r["run"], r["window"], int(r["cell"])), {})
            assert r["metric"] not in by_metric
            by_metric[r["metric"]] = float(r["value"])
            assert (r["block_se"] == "") == bool(int(r["short"]))
        assert set(values) == {
            (c.sid, side, i)
            for c in cohort("validation")
            if c.power == power
            for side in "ABC"
            for i in INTERIOR
        }
        for x in values.values():
            assert len(x) == 15 and np.isfinite(list(x.values())).all()
            assert abs(x["exb_corr"]) <= 1
            expected = x["ne"] * x["ne_rel"] * x["vr_rms"] * x["exb_corr"]
            assert x["exb_turb"] == pytest.approx(expected, rel=3e-9, abs=0)


def test_metrics_reduced_after_pairing():
    rows = records(HERE, "fig11.csv")
    summary = records(HERE, "fig11-summary.csv")
    assert len(summary) == len(SITES) * 15
    for item in summary:
        selected = {
            (r["run"], r["window"]): float(r["value"])
            for r in rows
            if r["site"] == item["site"] and r["metric"] == item["metric"]
        }
        assert len(selected) == 48
        a, b, c = np.array([[selected[r.sid, w] for r in cohort("validation")] for w in "ABC"])
        for label, x in (("AB", a), ("CB", c)):
            errors = abs(x - b)
            np.testing.assert_allclose(
                [float(item[f"median_abs_{label}"]), float(item[f"p90_abs_{label}"])],
                np.quantile(errors, [0.5, 0.9]),
                rtol=2e-7,
            )
        assert int(item["within_AB"]) == np.count_nonzero(abs(c - b) <= abs(a - b))
        assert int(item["same_sign"]) == np.count_nonzero(np.sign(c) == np.sign(b))
