"""The E5 availability mask leaves the original geometry split and E1 gates intact."""

import hashlib
import json
from collections import Counter
from dataclasses import replace

import numpy as np
import pytest

from forecast import data, e5_panel, exports


def test_train220_freezes_the_four_absences_not_an_arrival_order():
    cases = e5_panel.training()
    ids = [c.sid for c in cases]
    assert len(ids) == len(set(ids)) == 220
    assert hashlib.sha256("".join(s + "\n" for s in ids).encode()).hexdigest() == (
        "557b7c45d5773878e8c7fb674d523ca233a632df6c64a2bd11aef14facd5b074"
    )
    fit = [
        r["id"]
        for r in json.loads(exports.SPLIT.read_bytes())["runs"]
        if r["geometry_role"] == "fit"
    ]
    assert set(fit) - set(ids) == {"00054", "00111", "00179", "00241"}
    assert tuple(c for c in cases if c.first <= 32) == exports.cohort("train32")
    assert Counter(c.power for c in cases) == {0.1: 56, 0.5: 55, 1: 55, 5: 54}
    assert Counter(c.delta > 0 for c in cases) == {True: 109, False: 111}
    assert Counter(Counter(c.group for c in cases).values()) == {8: 24, 7: 4}
    assert all(c.role == "fit" for c in cases)
    assert not set(ids) & {c.sid for c in exports.cohort("validation")}
    with pytest.raises(ValueError, match="E1 roster"):
        exports.admit(next(c for c in cases if c.first > 32))


def test_train220_does_not_accept_a_different_220_or_a_partial_validation_panel():
    def row(case, n):
        return e5_panel.Receipt(case, hashlib.sha256(case.sid.encode()).hexdigest(), n, 123)

    train = [row(c, 820) for c in e5_panel.training()]
    valid = [row(c, 791) for c in exports.cohort("validation")]
    n, m = e5_panel.lengths(train, valid)
    assert sum(n) - len(n) == 180_180
    assert sum(m) - len(m) * 32 == 12_144
    assert sum(m) - len(m) * 35 == 12_096
    for wrong in (train[:-1], train[::-1], train[:-1] + train[:1], train[:-1] + valid[:1]):
        with pytest.raises(ValueError, match="E5 runs"):
            e5_panel.lengths(wrong, valid)
    with pytest.raises(ValueError, match="E5 runs"):
        e5_panel.lengths(train, valid[:-1])
    with pytest.raises(ValueError, match="Validation support"):
        e5_panel.lengths(train, [replace(valid[0], frames=792), *valid[1:]])


def test_train220_receipt_binds_case_and_indices_before_payload_access():
    case = next(c for c in e5_panel.training() if c.first > 32)
    frames = list(range(65))

    def receipt():
        clock = {
            "frame": frames,
            "time_s": (2e-6 * np.array(frames)).tolist(),
            "revision": [data.REVISIONS[0]] * len(frames),
        }
        core = json.dumps(
            {
                **clock,
                "fields": list(data.FIELDS),
                "units": [*data.UNITS.values(), "V"],
                "controls": {"kappa": case.kappa, "delta": case.delta, "power_MW": case.power},
            }
        ).encode()
        extra = json.dumps(
            {
                **clock,
                "missing": [],
                "fields_component_units": [[k, 0, v] for k, v in data.UNITS.items()],
            }
        ).encode()
        indices = {"core/index.json": core, "extended/index.json": extra}
        objects = {}
        for k in e5_panel.REQUIRED:
            content = indices.get(k, b"fixture")
            objects[k] = {
                "sha256": hashlib.sha256(content).hexdigest(),
                "bytes": len(content),
                "etag": '"' + "0" * 32 + '"',
            }
        raw = json.dumps(
            {
                "schema": 1,
                "id": case.sid,
                "role": "fit",
                "recipe": "a" * 40,
                "source_sha256": "b" * 64,
                "source_manifest": exports.PIN,
                "objects": objects,
            }
        ).encode()
        return raw, hashlib.sha256(raw).hexdigest(), core, extra

    marker, pin, a, b = receipt()
    assert e5_panel.inspect(case, marker, pin, a, b).frames == 65
    with pytest.raises(ValueError, match="outside"):
        e5_panel.inspect(replace(case, sid="00054"), marker, pin, a, b)
    with pytest.raises(ValueError, match="receipt"):
        e5_panel.inspect(case, marker, "0" * 64, a, b)
    with pytest.raises(ValueError, match="identity"):
        e5_panel.inspect(exports.cohort("validation")[0], marker, pin, a, b)
    with pytest.raises(ValueError, match="checksum"):
        e5_panel.inspect(case, marker, pin, a, b + b" ")
    frames.pop(0)
    with pytest.raises(ValueError, match="startup"):
        e5_panel.inspect(case, *receipt())
