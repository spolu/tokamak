import numpy as np
import pytest
from e0.physics import EV, MASS
from results.E5.shaping import atlas, profiles

from forecast import e5_panel
from freerun.radial import Plane


def plane():
    rng = np.random.default_rng(42)
    t, x, y = 200, 3, 24
    noise = rng.normal(size=(t, x, y))
    v = -100 * noise
    fields = np.zeros((t, 9, x, y))
    for i, species in enumerate(("elc", "ion")):
        fields[:, i] = (5 + 0.1 * noise) * 1e18
        e = (100 + noise) * EV * fields[:, i] / MASS[species]
        fields[:, i + 4] = e
        fields[:, i + 6] = 2 * e
    fields[:, 8] = noise
    return Plane(fields, v, np.zeros((x, y)), np.full((x, y), 1 / y))


def test_covariance_and_heat_keep_sign_and_units():
    p = plane()
    r = profiles.reduce_window(p, slice(100, 200))[0]
    n = p.fields[100:, 0, 0]
    velocity = p.exb[100:, 0]
    temp = 100 + p.fields[100:, 8, 0]
    assert r["ne"] == pytest.approx(n.mean() / 1e18)
    assert r["Ti"] == pytest.approx(temp.mean())
    assert r["exb_turb"] == pytest.approx(((n - n.mean()) * velocity).mean() / 1e20)
    q = 1.5 * EV * ((temp - temp.mean()) * n * velocity).mean() / 1e3
    assert r["Qi"] == pytest.approx(q)
    assert r["Qe"] == pytest.approx(q)
    assert q < 0 and r["Qi_se"] > 0


def test_one_density_failure_blocks_exactly_one_radius_and_window():
    ref = plane()
    ref.fields[100, 1, 1, 23] = 0
    rows = list(profiles.records(e5_panel.training()[0], ref, np.arange(300, 500) * 2e-6))
    assert len(rows) == 6
    assert [r["cell"] for r in rows] == [5, 12, 26] * 2
    assert [r["ni_bad"] for r in rows] == [0, 0, 0, 0, 1, 0]
    assert rows[4]["window"] == "B"
    for k in profiles.METRICS:
        assert [r[k] is None for r in rows] == [False] * 4 + [True, False]


def test_grid_respects_frozen_split_and_signed_delta():
    def case(c):
        return {"k": c.kappa, "d": c.delta, "p": c.power, "B": {12: [0, 0, [[int(c.sid)]]]}}

    cases = [case(c) for c in e5_panel.training()]
    v = atlas.grid(cases, 12, 0)
    assert v.shape == (4, 8, 8)
    assert np.isnan(v).sum() == 36
    assert np.isnan(v).all(axis=0).sum() == 8
    assert np.isnan(v[2, 1, 5])
    assert v[0, 0, 0] == 0 and v[0, 0, 7] == 28
    with pytest.raises(ValueError, match="Duplicate"):
        atlas.grid(cases + [cases[0]], 12, 0)
    with pytest.raises(ValueError, match="Incomplete"):
        atlas.grid(cases[:-1], 12, 0)


def test_loader_rejects_missing_case_and_hold(tmp_path):
    p = tmp_path / "data.csv"
    p.write_text("run,window,cell\n")
    with pytest.raises(ValueError, match="coverage"):
        atlas.load(p)
    (tmp_path / "HOLD").touch()
    with pytest.raises(RuntimeError, match="Stopped"):
        atlas.load(p)
