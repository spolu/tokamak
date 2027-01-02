"""An interim XXL-D comparison must not use a partial long run for terminal physics."""

from importlib import import_module
from itertools import combinations
from unittest.mock import Mock

import pytest

report = import_module("results.E5.e5-xxl-d.replays")
LONG, SHORT = report.compare.RUNS
CONTROLS = ("mo-d", "scale-l", "scale-xl")


@pytest.mark.parametrize(
    "chosen,expected",
    [(None, (LONG, SHORT)), ([], ()), ([SHORT], (SHORT,)), ([SHORT, LONG], (LONG, SHORT))],
)
def test_selected_terminals_only(monkeypatch, tmp_path, chosen, expected):
    names = CONTROLS + expected
    sources = dict.fromkeys(names, tmp_path)
    reduce = Mock(return_value=([], [], sources))
    export = Mock()
    monkeypatch.setattr(report.compare, "reduce", reduce)
    monkeypatch.setattr(report.scale, "export_verified", export)
    report.export(*range(4), tmp_path, "deployment", completed=chosen)
    reduce.assert_called_once_with(*range(4), "deployment", names)
    assert export.call_args.args == ([], sources, tmp_path)
    assert not export.call_args.kwargs["without_stability"]


@pytest.mark.parametrize("chosen", [[SHORT, SHORT], ["mo-d"], ["200000"]])
def test_bad_endpoint_selection(chosen, tmp_path):
    with pytest.raises(ValueError, match="Wrong XXL-D endpoints"):
        report.export(*range(4), tmp_path, "deployment", completed=chosen)


def test_completed_pairs(monkeypatch, tmp_path):
    names = CONTROLS + (LONG, SHORT)
    sources = dict.fromkeys(names, tmp_path)
    reducer = Mock(side_effect=RuntimeError("checked inputs"))
    monkeypatch.setattr(report.scale.replays, "export_verified", reducer)
    with pytest.raises(RuntimeError, match="checked inputs"):
        report.scale.export_verified([], sources, tmp_path, labels=report.compare.LABELS)
    assert reducer.call_args.kwargs == {"pairs": tuple(combinations(names, 2)), "control": "mo-d"}
