"""Check the evidence contract and pairwise site coverage without research data."""

import json
from importlib import import_module
from itertools import combinations

import numpy as np
import pytest

compare = import_module("results.E5.m-real.compare")
replays = import_module("results.E5.m-overlap.replays")


def test_probe_coefficient_and_fit_coefficient_are_both_required(tmp_path):
    panel = tmp_path / "panel"
    panel.mkdir()
    lanes = compare.PAIR
    draws = {key: {"10000": "same draws"} for key in lanes}
    (panel / "draws.json").write_text(json.dumps(draws))
    reference = {
        "settings": {
            "proofs": {"draws.json": "control"},
            "deterministic": True,
            "initial_sha256": "same init",
        }
    }
    probe = {"revision": "new", "initial": dict.fromkeys(lanes, "same init"), "rows": {}}
    for run in lanes:
        probe["rows"][run] = {
            "run": run,
            "size": run,
            "history": 4,
            "startup_mix": True,
            "ranks": 4,
            "local_batch": 2,
            "concurrent": True,
            "resume_exact": True,
            "warmup": 8,
            "steps": 100,
            "parity": {"relative": 0.001, "cosine": 0.999},
            "peak_bytes": 1,
            "device_bytes": 10,
            "objective": "mse+realizability",
            "overlap_policy": compare.mo.policy(run),
            "deterministic": True,
            "initial_sha256": "same init",
            "draw_sha256": "probe draws",
        }

    def check():
        (panel / "preflight.json").write_text(json.dumps(probe))
        compare.verify_panel(tmp_path, lanes, "new", reference, draws[lanes[0]], "probe draws")

    check()  # The probes may precede the run identities.
    a, b = lanes
    probe["rows"][a]["overlap_policy"] = compare.mo.policy(b)
    with pytest.raises(ValueError, match="Wrong preflight"):
        check()
    probe["rows"][a]["overlap_policy"] = compare.mo.policy(a)
    settings = reference["settings"] | {
        "run": a,
        "proofs": {"draws.json": compare.exports.digest(panel / "draws.json")},
        "devices": list(compare.DEVICES[a]),
        "objective": "mse+realizability",
        "overlap_policy": compare.mo.policy(a),
    }
    (tmp_path / a).mkdir()
    identity = tmp_path / a / "identity.json"
    identity.write_text(json.dumps({"revision": "new", "settings": settings}))
    check()
    settings["overlap_policy"]["penalty"]["weight"] = 1.0
    identity.write_text(json.dumps({"revision": "new", "settings": settings}))
    with pytest.raises(ValueError, match="Changed fit contract"):
        check()


def test_site_effects_intersect_only_the_compared_weights():
    names = tuple(compare.LABELS)
    panels = {m: {} for m in names}
    ids = list(range(16))
    for sid in ids:
        truth = np.ones(6)
        for w in replays.site_errors.WINDOWS:
            for cell in replays.site_errors.SITES:
                for i, model in enumerate(names):
                    missing = i in (1, 2) and sid == i
                    value = None if missing else truth + i
                    panels[model][sid, w, cell] = (truth, value, "density" if missing else "")
    pairs = tuple(combinations(names, 2))
    rows = list(replays.site_contrasts(ids, panels, pairs=pairs))
    assert len(rows) == 6 * 3 * 3
    for table, r in rows:
        assert table == "site-pairs"
        a, b = r["baseline"], r["alternative"]
        assert (a, b) in pairs
        assert r["runs"] == 16 - int(a in compare.PAIR) - int(b in compare.PAIR)
        assert r["change"] == pytest.approx(names.index(b) - names.index(a))
