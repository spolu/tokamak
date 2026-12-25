"""Check the paired XL conclusions using only the public aggregate tables."""

from collections import Counter

import numpy as np
import pytest
from results.E5.batch.compare import ROOT
from results.E5.batch.endpoint import MODELS
from results.E5.grid.curves import read


@pytest.mark.parametrize("batch", [4, 8])
def test_endpoint_forecasts_and_physics(batch):
    tag = f"b{batch}"
    name = MODELS[tag]
    path = ROOT / "physics"
    rows = [r for r in read(ROOT / "progress.csv") if int(r["batch"]) == batch]
    full = [r for r in rows if r["scope"] == "full"]
    assert [int(r["step"]) for r in full] == list(range(50_000, 400_001, 50_000))
    assert all(int(r["step"]) * batch == int(r["targets"]) for r in rows)
    assert len(rows) == 49 and min(full, key=lambda r: float(r["reset"])) == full[-1]
    assert full[-1]["train"] and all(not r["train"] for r in full[:-1])
    forecast = [r for r in read(path / "forecasts.csv") if r["model"] == name]
    assert len(forecast) == 144 and set(Counter(r["run"] for r in forecast).values()) == {9}
    for key, fields in (
        ("reset", ["reset"]),
        ("four", [f"lead_{i}" for i in range(1, 5)]),
        ("lead4", ["lead_4"]),
    ):
        mse = np.mean([float(r[f]) for r in forecast for f in fields])
        assert mse == pytest.approx(float(full[-1][key]), rel=1e-8)
    (screen,) = [r for r in read(path / "screen.csv") if r["model"] == name]
    assert int(screen["stable"]) == (7 if batch == 4 else 0)
    assert screen["reasons"] == "stability" and screen["eligible"] == "False"
    assert screen["power_pass"] == screen["power_resolved"] == "21"
    cold = [
        r
        for r in read(path / "cold-validity.csv")
        if r["model"] == tag and r["window"] == "trajectory"
    ]
    assert len(cold) == 96 and all(r["complete"] == "1" and not r["failure"] for r in cold)
    assert len({r["run"] for r in cold if r["grid_fail"] == "1"}) == 16
    assert sum(int(r["observed"]) for r in cold) == 6 * 12640


def test_reversal_and_missing_support():
    path = ROOT / "physics"
    summary = read(path / "summary.csv")
    profiles = [r for r in read(path / "profiles.csv") if r["metric"] == "exb_turb"]
    sites = read(path / "separatrix.csv")
    ids = sorted({r["run"] for r in profiles})
    assert len(ids) == 16 and len(summary) == 6 and len(profiles) == 3 * 16 * 34
    for tag, name in MODELS.items():
        for window in ("age", "tail", "warm"):
            (row,) = [r for r in summary if (r["window"], r["model"]) == (window, name)]
            selected = [r for r in profiles if r["window"] == window]
            ratios = {
                r["run"]: float(r["ratio"])
                for r in sites
                if r["model"] == name and r["window"] == window
            }
            assert len(ratios) == 16
            errors = []
            for sid in ids:
                group = [r for r in selected if r["run"] == sid]
                assert [int(r["cell"]) for r in group] == list(range(1, 35))
                b = np.array([float(r["B"]) for r in group])
                a = np.array([float(r[tag] or "nan") for r in group])
                assert b[11] > 0 and ratios[sid] == pytest.approx(a[11] / b[11])
                if np.isfinite(a).all():
                    errors.append(abs(a - b).sum() / abs(b).sum())
            assert int(row["inward"]) == sum(x < 0 for x in ratios.values())
            assert int(row["half"]) == sum(x >= 0.5 for x in ratios.values())
            assert int(row["radial_support"]) == len(errors)
            assert bool(row["flux_relative_l1"]) == (len(errors) == 16)
            for side, fill in (("lower", 0), ("upper", np.inf)):
                bound = np.median(errors + [fill] * (16 - len(errors)))
                assert float(row[f"flux_l1_{side}"]) == pytest.approx(bound, rel=1e-7)
            if window == "tail":
                assert int(row["inward"]) == (7 if tag == "b4" else 8)
            if window == "warm":
                assert int(row["half"]) == 16
    holes = [r for r in read(path / "hole-errors.csv") if r["metric"] == "H"]
    assert len(holes) == 6
    for row in holes:
        blocked = row["model"] == MODELS["b4"] and row["window"] != "warm"
        assert int(row["support"]) == (15 if blocked else 16)
        assert bool(row["C_median"]) == (not blocked)
