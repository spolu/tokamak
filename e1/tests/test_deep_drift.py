import numpy as np
import pytest
from results.E5.deep.cold.tables import median_range, read
from results.E5.deep.drift import extract as d


def test_anchor_is_excluded_and_missing_cells_block_score():
    truth = np.ones((15, 34))
    model = truth.copy()
    model[d.TI] *= 2
    fit = d.rescale(truth, model, 12)
    assert fit["Ti_raw"] == 1 and fit["Ti_scaled"] == 0
    model[d.TI, 11] = 4
    assert d.rescale(truth, model, 12)["Ti_raw"] == 1
    assert d.rescale(truth, model, 12)["Ti_scaled"] == 0.5
    model[d.TI, 2] = np.nan
    assert d.rescale(truth, model, 12)["Ti_scaled"] is None
    with pytest.raises(ValueError):
        d.rescale(truth, model, 3)


def test_heat_decomposition_against_direct_weighted_products():
    t = np.linspace(-1, 1, 100)[:, None, None]
    y = np.array([-0.7, 0.3, 1.3])[None, None, :]
    w = np.array([0.5, 0.3, 0.2])
    a = 125 + 10 * t + 3 * y
    b = 1e20 * (1 + t - 2 * y)

    def avg(x):
        return (x * w).sum(-1)

    trace = np.zeros((100, 3, len(d.sm.TRACE)))
    trace[:, :, d.IT] = avg(a)
    trace[:, :, d.IG] = avg(b)
    v = np.zeros((15, 34))
    v[d.TI] = avg(a).mean()
    v[d.GI] = avg(b).mean()
    v[d.QI] = d.FACTOR * avg((a - avg(a).mean()) * (b - avg(b).mean())).mean()
    q, space, time = d.covariance(trace, v).T
    direct = d.FACTOR * avg((a - avg(a)[..., None]) * (b - avg(b)[..., None])).mean()
    np.testing.assert_allclose(space, direct)
    np.testing.assert_allclose(q, space + time)
    assert (space < 0).all() and (time > 0).all()
    with pytest.raises(ValueError):
        d.covariance(trace[1:], v)


def test_drift_published_support_and_matched_power():
    a = read(d.HERE / "history.csv")
    assert len(a) == 1440 and min(int(r["switch_frame"]) for r in a) > 199
    keys = {(r["kappa"], r["delta"], r["power_MW"], int(r["first"]), r["cell"]): r for r in a}
    assert len(keys) == len(a)
    pairs = [
        (r, keys[k, s, "0.1", f, j])
        for (k, s, p, f, j), r in keys.items()
        if f < 500 and float(p) == 1
    ]
    assert len(pairs) == 240
    for name in ("deep", "relative", "mse"):
        assert all(
            abs(float(hi[name + "_Ti"]) - float(lo[name + "_Ti"]))
            < float(hi["gkeyll_Ti"]) - float(lo["gkeyll_Ti"])
            for hi, lo in pairs
        )
    scale = [
        r
        for r in read(d.HERE / "scales.csv")
        if r["model"] == "deep" and r["window"] == "tail" and r["anchor"] == "12"
    ]
    assert [r["run"] for r in scale if not r["Ti_scaled"]] == ["00047"]
    lo, hi = median_range([float(r["Ti_scaled"] or "nan") for r in scale])
    np.testing.assert_allclose([lo, hi], [0.0318921, 0.0370235], atol=1e-6)
    heat = read(d.HERE / "heat.csv")
    assert len(heat) == 288
    for r in heat:
        for main, tag in (("gkeyll", "g"), ("forecast", "f")):
            assert float(r[main]) == pytest.approx(
                float(r[tag + "_space"]) + float(r[tag + "_time"]), abs=0.0002
            )
