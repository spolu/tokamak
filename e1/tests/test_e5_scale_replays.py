"""The M-D control has its own support. Never import A or its matched flags."""

from importlib import import_module
from itertools import combinations

import numpy as np
import pytest

scale = import_module("results.E5.e5-scale.replays")


def test_d_reference_and_pair_specific_support():
    names = tuple(scale.compare.LABELS)
    assert names == ("mo-d", "scale-l", "scale-xl")
    ids = list(range(16))
    panels = {m: {} for m in names}
    for i, model in enumerate(names):
        for sid in ids:
            for window in scale.replays.site_errors.WINDOWS:
                for cell in scale.replays.site_errors.SITES:
                    actual = np.ones(6)
                    gap = "density" if i and sid == i else ""
                    predicted = None if gap else actual + i
                    panels[model][sid, window, cell] = (actual, predicted, gap)
    pairs = tuple(combinations(names, 2))
    rows = list(scale.replays.site_contrasts(ids, panels, pairs=pairs, control=names[0]))
    assert len(rows) == 27
    for table, row in rows:
        a, b = row["baseline"], row["alternative"]
        assert table == "site-pairs" and (a, b) in pairs
        assert row["runs"] == (15 if a == names[0] else 14)
        assert row["change"] == pytest.approx(names.index(b) - names.index(a))
        assert row["wins"] == 0
    panels[names[2]][0, "tail", 12] = (np.ones(6) * 2, np.ones(6), "")
    with pytest.raises(ValueError, match="Different site references"):
        list(scale.replays.site_contrasts(ids, panels, pairs=pairs, control=names[0]))
