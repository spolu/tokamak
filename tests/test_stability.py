import numpy as np
import pytest
from numpy.testing import assert_allclose
from test_floor import toy

from e0 import floor, stability


def history():
    row = toy(1)
    data = {
        k: np.concatenate([v[:100], v])
        for k, v in row.items()
        if isinstance(v, np.ndarray) and v.shape[0] == 200
    }
    data.update(
        weight=row["weight"],
        grad_b_x=row["grad_b_x"],
        frame=np.arange(300),
        time_s=np.arange(300) * 2e-6,
        revision=np.repeat(row["reference_revision"], 300),
    )
    return row, data


def test_extra_windows_and_crosscheck():
    row, data = history()
    data["weight"][:] = np.linspace(1, 2, 24) / 36
    limits = {name: np.ones(3) for name in floor.SIGNALS}
    scores = {
        k: {"runs": {"00044": floor.pair(v, limits)}}
        for k, v in (("core", row), ("moment9", floor.moment_run(row)))
    }
    cuts = stability.windows(data)
    assert cuts["startup"]["frames"] == [0, 49]
    assert cuts["100us"][-1]["frames"] == [250, 299]
    assert cuts["200us"][1]["frames"] == [100, 199]
    stability.verify_windows("00044", cuts, scores)
    assert_allclose(stability.compare(row)["Te"]["relative"], 0, atol=1e-14)
    cuts["200us"][1]["moment9"]["Qe"][1] *= -1
    with pytest.raises(ValueError, match="mismatch"):
        stability.verify_windows("00044", cuts, scores)


def test_no_rewindow_or_replacement():
    row, data = history()
    data["revision"][:74] = "75c25360e3de"
    data["moment9"][105, 0, 1, 0] = 0
    cuts = stability.windows(data)
    assert not cuts["startup"]["final_revision"]
    assert "inconclusive" in cuts["100us"][1]
    assert "inconclusive" in cuts["200us"][0]
    a = cuts["200us"][1]
    assert a["nonpositive"][0] == 1 and "core" in a and "moment9" not in a
    assert "moment9" in cuts["200us"][2]
    row["moment9"][5, 0, 1, 0] = 0
    assert "inconclusive" in stability.compare(row)
    data["frame"][260:] += 1
    assert "inconclusive" in stability.windows(data)["200us"][-1]
