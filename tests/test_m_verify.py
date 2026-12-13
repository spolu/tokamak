"""Support must be calculated per shot before aggregating by campaign."""

from pathlib import Path

import numpy as np
import pytest


def test_recount_rejects_split_shots(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from m_verify import groups

    shots = np.repeat([3, 5, 7], 10)
    campaigns = np.repeat(["M5", "M7", "M7"], 10)
    counts = np.repeat([79, 80, 100], 10)
    valid = np.arange(30) < 17
    result = groups(shots, campaigns, counts, valid, 80)
    assert result["M5"]["valid_fields"] == 10
    assert result["M5"]["joint_shots"] == 0
    assert result["M7"]["joint"] == 7
    assert result["all"]["joint_shots"] == 1
    assert result["all"]["supported_sensors"] == 20
    campaigns[1] = "M7"
    with pytest.raises(ValueError, match="Split shot"):
        groups(shots, campaigns, counts, valid, 80)
    with pytest.raises(ValueError, match="Incomplete"):
        groups(shots[:-1], campaigns[:-1], counts[:-1], valid[:-1], 80)
