"""Post-review train32 increment. One explicit operation, one run, no automatic retries."""

import argparse
import hashlib
import json
import os
import re
from collections import Counter
from pathlib import Path

from e0.catalog import TrainingIncrement, capture_row
from e0.export import export
from e0.fetch import fetch
from e0.manifest import PILOT, PIN, runs

ADDITIONAL_BYTES = 8_294_928_863_744


def increment():
    rows = [
        row
        for row in runs()
        if row["geometry_role"] == "fit" and row["geometry_first_train_size"] == 32
    ]
    if (
        len(rows) != 24
        or sum(x["listed_bytes"] for x in rows) != ADDITIONAL_BYTES
        or sorted(Counter(x["shape_block"] for x in rows).values()) != [8, 8, 8]
        or set(PILOT).intersection(x["id"] for x in rows)
    ):
        raise ValueError("Wrong train32 increment")
    return sorted(rows, key=lambda x: (-x["listed_bytes"], x["id"]))


def validation_runs():
    rows = [r for r in runs() if r["geometry_role"] == "select"]
    if (
        len(rows) != 16
        or sum(r["listed_bytes"] for r in rows) != 4_627_220_716_032
        or sorted(Counter(r["shape_block"] for r in rows).values()) != [8, 8]
        or any(r["geometry_first_train_size"] != 0 for r in rows)
    ):
        raise ValueError("Wrong validation cohort")
    return sorted(rows, key=lambda x: (-x["listed_bytes"], x["id"]))


def authorize(sid, review, approved_digest, *, validation=False, tier=None):
    """Caller pins the reviewed evidence and the intended split, never infer from a path."""
    if tier is not None and not isinstance(tier, TrainingIncrement):
        raise ValueError("Use a named training increment")
    row = capture_row(
        sid, extension=tier if tier is not None else not validation, validation=validation
    )
    if tier is None and row not in (validation_runs() if validation else increment()):
        raise ValueError("Unreviewed cohort")
    raw = review.read_bytes()
    if hashlib.sha256(raw).hexdigest() != approved_digest:
        raise ValueError("Unreviewed pilot evidence")
    evidence = json.loads(raw)
    hashes = [evidence["table_sha256"], evidence["scores_sha256"]]
    pilots = evidence["pilot"]
    if evidence["manifest"] != PIN or set(pilots) != set(PILOT):
        raise ValueError("Incomplete pilot")
    hashes.extend(pilots[k]["report"] for k in PILOT)
    if not all(re.fullmatch("[0-9a-f]{64}", v) for v in hashes) or len(set(hashes)) != len(hashes):
        raise ValueError("Missing or repeated pilot evidence")
    for name in ("core", "extended", "kinetic"):
        sizes = [pilots[k]["sizes"][name] for k in PILOT]
        if min(sizes) <= 0 or sum(sizes) != evidence["total_bytes"][name]:
            raise ValueError("Invalid pilot size ledger")
    return row


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("download", "reduce"))
    parser.add_argument("sid")
    parser.add_argument("scratch", type=Path)
    parser.add_argument("--review", type=Path, required=True)
    parser.add_argument("--reviewed-sha256", required=True)
    parser.add_argument("--temp", type=Path)
    args = parser.parse_args()
    row = authorize(args.sid, args.review, args.reviewed_sha256)
    if args.action == "download":
        fetch(row, args.scratch)
    else:
        export(args.scratch / (args.sid + ".tar"), args.scratch / "export", args.temp, extension=True)
