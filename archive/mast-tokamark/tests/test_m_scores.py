"""Support and panel integrity checks in the offline M-1 scorer."""

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


@pytest.fixture
def scores(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import m_scores

    return m_scores


def test_reject_incomplete_runs(scores):
    with pytest.raises(ValueError, match="matched"):
        scores.summary({"A": [{}] * 5, "B": [{}] * 5, "C": [{}] * 5, "D": [{}] * 4})


@pytest.mark.parametrize(
    ("ci", "d", "expected"),
    [
        ((-3, -1), [-2, -1, -1, 0, -1], "D"),
        ((1, 2), [1, 2, 3, 1, -1], "C"),
        ((0, 2), [1, 1, 1, 1, 1], "unresolved"),
        ((-1, 1), [-1, -1, -1, -1, -1], "unresolved"),
        ((1, 2), [2, 2, 2, -1, -1], "unresolved"),
    ],
)
def test_primary_paired_rule(scores, ci, d, expected):
    assert scores.primary({"ci95": ci, "delta_by_seed": d}) == expected


def test_panel_only_scores_known_evictions(scores, tmp_path):
    class Sample:
        inputs = SimpleNamespace(profiles=torch.ones(2, 10, 120, 2), sensors=torch.ones(2, 10, 115))

        def __len__(self):
            return 2

    data = Sample()
    data.inputs.sensors[1, 2, 3] = torch.nan
    aux = {
        "field_codes": torch.zeros(2, 10, 259),
        "profile_mask": torch.zeros(2, 10, 120, 1, dtype=torch.bool),
        "sensor_mask": torch.zeros(2, 10, 115, dtype=torch.bool),
        "profiles": torch.zeros(2),
        "sensors": torch.zeros(1),
    }
    aux["profile_mask"][1, 2, 3] = True
    aux["sensor_mask"][:, 2, 3] = True

    def verify():
        torch.save(aux, tmp_path / "panel.pt")
        return scores.panel_check(tmp_path, data)

    identity = verify()
    aux["profile_mask"][1, 2, 3] = False
    aux["profile_mask"][1, 3, 3] = True
    assert verify() != identity
    aux["sensors"] = torch.zeros(2)
    with pytest.raises(ValueError, match="support"):
        verify()
    aux["sensors"] = torch.zeros(1)
    aux["field_codes"][1, 1, 1] = torch.nan
    with pytest.raises(ValueError, match="outputs"):
        verify()
