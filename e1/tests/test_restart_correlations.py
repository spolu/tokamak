import numpy as np
import pytest
from results.E3.restart_correlations import difference, rows, unit_fluctuations
from results.E3.restart_forecast import measure

from freerun.diagnostics import horizon


def test_matched_and_origin_are_different_questions():
    rng = np.random.default_rng(42)
    a = rng.normal(size=(4, 9, 3, 5, 2))
    # A time- and location-dependent profile does not change y fluctuations.
    b = 2 * a + rng.normal(size=(4, 9, 3, 1, 2))
    table = {
        (mode, left, right, lead): rho
        for _, mode, left, right, lead, field, rho, _ in rows("low", {"d0": a, "plus": b})
        if field == "mean9"
    }
    reference = horizon(a[0], a[1:], b[1:], np.ones(9))
    assert table["origin", "d0", "d0", 0] == 1
    for lead in reference["leads"]:
        t = lead["lead_us"]
        assert table["matched", "d0", "plus", t] == pytest.approx(1)
        assert table["origin", "d0", "d0", t] == pytest.approx(np.mean(lead["gkeyll"]))


def test_change_is_not_forecast_error():
    x = np.array([1.0, -1.0, 0.0, 0.0]).reshape(1, 1, 1, 4, 1)
    y = np.roll(x, 2, axis=3)
    archive = np.concatenate((x, y))
    (correct,) = measure(archive, archive)
    (opposite,) = measure(archive, np.concatenate((x, -y)))
    assert correct["step_mse"] == opposite["step_mse"] == 1
    assert correct["archive_mse"] == 0
    assert opposite["archive_mse"] == opposite["fluctuation_mse"] == 2
    assert opposite["rho"] == pytest.approx(-1)
    (shifted,) = measure(archive, np.concatenate((x, y + 3)))
    assert shifted["archive_mse"] == shifted["mean_mse"] == 9
    assert shifted["rho"] == pytest.approx(1)


def test_small_decorrelation_and_invalid_support():
    x = np.array([1.0, -1.0, 0.0, 0.0]).reshape(1, 1, 1, 4, 1)
    y = x + 1e-10 * np.roll(x, 2, axis=3)
    a, b = map(unit_fluctuations, (x, y))
    loss = difference(a, b).item()
    assert 1 - loss == 1
    assert loss == pytest.approx(5e-21, abs=1e-34)
    assert difference(a, -a).item() == pytest.approx(2)
    with pytest.raises(ValueError, match="Undefined"):
        unit_fluctuations(np.ones_like(x))
    with pytest.raises(ValueError, match="Unmatched"):
        difference(a, b[:0])
