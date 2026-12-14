"""Verify the frozen TCV scan before opening any payload. No geometry-test endpoint."""

import argparse
import hashlib
import itertools
import json
import re
from collections import Counter
from pathlib import Path

PATH = Path("Gkeyll TCV run splits.json")
PIN = "b4143ea96c5e437f22a1174d61c610075f89c7414fd0f8efe621e3e1bbdcae2f"
BASE = "https://portal.nersc.gov/archive/home/a/ah1032/www/gkeyll_tcv_miller_scan/"
PILOT = ("00192", "00193", "00194", "00195", "00220", "00221", "00222", "00223")
LADDER = (8, 32, 64, 160, 224)
TEST = {(1.1, 0.30), (1.7, 0.45)}
VALID = {(1.2, 0.15), (1.8, 0.60)}


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def runs():
    raw = PATH.read_bytes()
    if hashlib.sha256(raw).hexdigest() != PIN:
        raise ValueError("Unrecognized split manifest")
    rows = json.loads(raw)["runs"]
    grid = itertools.product(
        [i / 10 for i in range(11, 19)],
        [-0.6, -0.45, -0.3, -0.15, 0.15, 0.3, 0.45, 0.6],
        [0.1, 0.5, 1.0, 5.0],
    )
    for i, (row, (k, d, p)) in enumerate(zip(rows, grid, strict=True)):
        sid = f"{i:05d}"
        role = "test" if (k, abs(d)) in TEST else "select" if (k, abs(d)) in VALID else "fit"
        ladder = row["geometry_first_train_size"]
        if (
            row["id"],
            row["kappa"],
            row["delta"],
            row["power_MW"],
            row["geometry_role"],
            row["shape_block"],
        ) != (sid, k, d, p, role, f"k{k:.1f}_absdelta{abs(d):.2f}"):
            raise ValueError(f"Unexpected shape, split or power: {sid}")
        if (ladder not in LADDER if role == "fit" else ladder != 0) or (ladder == 8) != (sid in PILOT):
            raise ValueError("Invalid training subset")
        if (
            row["archive"] != f"{BASE}gkeyll_tcv_miller_scan_{sid}.tar"
            or not 0 < row["listed_bytes"] <= 380_000_000_000
            or row["listed_bytes"] % 512
        ):
            raise ValueError("Unexpected archive")
    return rows


def admission(sid, *, pilot=True):
    row = next((x for x in runs() if x["id"] == sid), None)
    if not row or row["geometry_role"] not in ("fit", "select") or (pilot and sid not in PILOT):
        raise ValueError("Not in the admitted E0 cohort")
    return row


def audit(source):
    rows = runs()
    params = source / "parameter_table.txt"
    index = source / "listing.html"
    values = [
        line.split("|")
        for line in params.read_text().splitlines()
        if line.strip() and not line.startswith("#")
    ]
    files = re.findall(
        r'align="right">(\d+)</td>.*?href="([^"]+/gkeyll_tcv_miller_scan_\d{5}\.tar)"',
        index.read_text(),
    )
    expected = {(x["listed_bytes"], x["archive"]) for x in rows}
    if (
        len(files) != 256
        or {(int(n), "https://portal.nersc.gov" + path) for n, path in files} != expected
    ):
        raise ValueError("HPSS archive index differs from manifest")
    for x, (sid, k, d, p) in zip(rows, values, strict=True):
        if (sid.strip(), float(k), float(d), float(p) / 1e6) != (
            x["id"],
            x["kappa"],
            x["delta"],
            x["power_MW"],
        ):
            raise ValueError("Parameter mismatch: " + x["id"])
    subsets = {
        f"train{n}": [x for x in rows if 0 < x["geometry_first_train_size"] <= n] for n in LADDER
    }
    for n, subset in zip(LADDER, subsets.values(), strict=True):
        if len(subset) != n or set(Counter(x["shape_block"] for x in subset).values()) != {8}:
            raise ValueError("Incomplete training blocks")
    subsets.update(
        {role: [x for x in rows if x["geometry_role"] == role] for role in ("select", "test")}
    )
    return {
        "manifest_sha256": PIN,
        "listing_sha256": digest(index),
        "parameters_sha256": digest(params),
        "metadata_only": True,
        "subsets": {
            k: {
                "runs": len(group),
                "listed_bytes": sum(x["listed_bytes"] for x in group),
                "ids": [x["id"] for x in group],
            }
            for k, group in subsets.items()
        },
        "size_flags": {x["id"]: x["size_flag"] for x in rows if x["size_flag"]},
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    print(json.dumps(audit(p.parse_args().source), indent=2))
