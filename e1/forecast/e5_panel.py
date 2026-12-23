"""E5 geometry roster and offline E0 receipt checks. No change to historical admission."""

import hashlib
import json
import re
from collections import Counter
from dataclasses import dataclass
from functools import cache

from . import data, exports, startup

TRAIN = 220
VALID = 16
UNAVAILABLE = frozenset({"00054", "00111", "00179", "00241"})
REQUIRED = (*exports.INPUTS, exports.REFERENCE)


@cache
def training():
    """Filter the frozen fit rows in place, never pick the first 220 markers to arrive."""
    raw = exports.SPLIT.read_bytes()
    if hashlib.sha256(raw).hexdigest() != exports.PIN:
        raise ValueError("Split manifest changed")
    fit = [r for r in json.loads(raw)["runs"] if r["geometry_role"] == "fit"]
    if len(fit) != 224 or not UNAVAILABLE <= {r["id"] for r in fit}:
        raise ValueError("Unavailable runs must belong to the frozen training split")
    cases = tuple(
        exports.Case(
            r["id"],
            "fit",
            r["shape_block"],
            r["kappa"],
            r["delta"],
            r["power_MW"],
            r["geometry_first_train_size"],
        )
        for r in fit
        if r["id"] not in UNAVAILABLE
    )
    sizes = Counter(c.group for c in cases)
    if (
        len(cases) != TRAIN
        or len({c.sid for c in cases}) != TRAIN
        or Counter(sizes.values()) != {8: 24, 7: 4}
        or not set(exports.cohort("train32")) <= set(cases)
    ):
        raise ValueError("Unexpected train220 composition")
    return cases


@dataclass(frozen=True)
class Receipt:
    case: exports.Case
    marker_sha256: str
    frames: int
    input_bytes: int


def inspect(case, marker, pin, core, extended):
    """Check one pinned marker and its two index byte strings, not the field payloads."""
    if case not in training() and case not in exports.cohort("validation"):
        raise ValueError("Case outside the E5 roster")
    if len(marker) > exports.MAX_MARKER or hashlib.sha256(marker).hexdigest() != pin:
        raise ValueError("E0 receipt mismatch")
    m = json.loads(marker)
    if (
        m["schema"] != 1
        or m["id"] != case.sid
        or m["role"] != case.role
        or m["source_manifest"] != exports.PIN
        or not re.fullmatch("[0-9a-f]{40}", m["recipe"])
        or not re.fullmatch("[0-9a-f]{64}", m["source_sha256"])
    ):
        raise ValueError("Wrong E0 marker identity")
    objects = m["objects"]
    for key in REQUIRED:
        obj = objects.get(key, {})
        if (
            type(obj.get("bytes")) is not int
            or not 0 < obj["bytes"] <= 4_000_000_000
            or not re.fullmatch("[0-9a-f]{64}", obj.get("sha256", ""))
            or not re.fullmatch(r'"[0-9a-f]{32}(-[0-9]+)?"', obj.get("etag", ""))
        ):
            raise ValueError("Invalid E5 input metadata: " + key)
    for name, blob in (("core/index.json", core), ("extended/index.json", extended)):
        obj = objects[name]
        if len(blob) != obj["bytes"] or hashlib.sha256(blob).hexdigest() != obj["sha256"]:
            raise ValueError("Index checksum mismatch: " + name)
    a, b = json.loads(core), json.loads(extended)
    if a["controls"] != dict(zip(data.CONTROLS, (case.kappa, case.delta, case.power), strict=True)):
        raise ValueError("Controls disagree with frozen split")
    data.columns(a, b)
    frame, _, _ = data.clock(a, b)
    (n,) = startup.lengths([frame])
    if n < startup.SUPPORT + 16 + (3 if case.role == "select" else 0):
        raise ValueError("Insufficient monitor origins")
    return Receipt(case, pin, n, sum(objects[k]["bytes"] for k in REQUIRED))


def lengths(train, valid):
    """Return sampler and scoring lengths only for the two complete, ordered panels."""
    sizes = []
    for rows, expected in ((train, training()), (valid, exports.cohort("validation"))):
        rows = tuple(rows)
        if tuple(r.case for r in rows) != expected:
            raise ValueError("Missing, substituted or out-of-order E5 runs")
        sizes.append(tuple(r.frames for r in rows))
    if len(sizes[1]) != VALID or sum(sizes[1]) != 12_656:
        raise ValueError("Validation support changed")
    return tuple(sizes)
