"""Check the frozen energy audit using the Zarr library and a beam-label sensitivity."""

import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import zarr
from energy_data import CACHE, KEYS, PRIVATE, PUBLIC, cohort, load
from zarr.core.buffer import default_buffer_prototype

from tokop.cli.budget import atomic_json
from tokop.data.source import RAW, digest


def verify_arrays(sid):
    partial = CACHE / f"{sid}.partial"
    raw = RAW / f"{sid}.zarr"
    meta = json.loads((partial / ".zmetadata").read_text())["metadata"]
    data, attrs = load(sid)
    buf = default_buffer_prototype().buffer.from_bytes
    for k in KEYS:
        source = raw / k if (raw / k / ".zarray").is_file() else partial / k
        store = {p.name: buf(p.read_bytes()) for p in source.iterdir() if p.name[0].isdigit()}
        store[".zarray"] = buf(json.dumps(meta[k + "/.zarray"]).encode())
        a = zarr.open_array(store=store, mode="r", zarr_format=2)
        np.testing.assert_array_equal(a[:], data[k], strict=True)
        if attrs[k] != meta[k + "/.zattrs"]:
            raise ValueError(f"Metadata mismatch for {k}")
    return data["summary/power_nbi"], attrs["summary/power_nbi"]["label"].strip()


def check_records(records, summary):
    for k, s in summary["shot_medians"].items():
        v = [r["metrics"][k] for r in records.values() if k in r["metrics"]]
        if len(v) != s["shots"]:
            raise ValueError("Support changed")
        np.testing.assert_array_equal(np.percentile(v, [10, 50, 90]), [s["p10"], s["median"], s["p90"]])


def main():
    ids, _ = cohort()
    path = PUBLIC / "05-energy.json"
    summary = json.loads(path.read_text())
    for name, value in summary["code"].items():
        if digest(Path(__file__).with_name(name + ".py")) != value:
            raise RuntimeError("Frozen energy analysis changed")
    hashes = {str(sid): digest(CACHE / f"{sid}.npz") for sid in ids}
    if sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest() != summary["data_sha256"]:
        raise RuntimeError("Changed inputs")
    results = {}
    for name, subset in [("development", ids[:20]), ("audit", ids[20:])]:
        records = json.loads((PRIVATE / f"energy-{name}.json").read_text())
        if set(records) != set(map(str, subset)):
            raise ValueError("Incomplete records")
        check_records(records, summary[name])
        for sid in subset:
            beam, label = verify_arrays(sid)
            if name == "audit":
                results.setdefault(label or "blank", []).append(
                    (float(np.nanmax(beam)), records[str(sid)])
                )
        print("Verified", name, len(subset), "shots", flush=True)
    by_label = {}
    for label, rows in results.items():
        maxima = [m for m, _ in rows]
        kept = [r for _, r in rows if "nbi_kj" in r["metrics"]]
        by_label[label] = {
            "shots": len(rows),
            "supported": len(kept),
            "intervals": sum(r["counts"]["paired_intervals"] for r in kept),
            "raw_max_per_shot_range": [min(maxima), max(maxima)],
            "shot_medians_kj": {
                k: np.median([r["metrics"][k] for r in kept])
                for k in ("nbi_kj", "static_proxy_kj", "dynamic_proxy_kj")
            },
        }
    audits = summary["audit"]
    gate = (
        audits["counts"]["shots_mapped"] >= 50
        and audits["shot_medians"]["surface_check_max"]["p90"] <= 0.01
    )
    out = {
        "audit_sha256": digest(path),
        "verified_arrays": len(ids) * len(KEYS),
        "geometry_feasibility_only": gate,
        "posthoc_nbi_label": by_label,
    }
    atomic_json(PUBLIC / "05-verification.json", out)
    print(out)


if __name__ == "__main__":
    main()
