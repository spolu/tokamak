"""Check recorded controls, exact cut semantics and perturbation invariance. No test access."""

import json
from collections import Counter

import numpy as np
import torch
from followup_gpu import check_past, settings
from radial_response import PUBLIC

from tokop.cli.campaign import initialize
from tokop.data.full import DATA, load_data
from tokop.data.source import RAW, digest
from tokop.data.windows import CONTROLS
from tokop.run import inputs, save_json

MEANING = (
    "Plasma current target (PCS); no as-of revision history",
    "Line-integrated density target (PCS); no as-of revision history",
    "Recorded total neutral beam power; neither command nor deposited electron heat",
    "Integrated gas count; not flow rate or shell fueling",
)


def census(w, stats, trial):
    # Two interventions: flip finite/missing on all withheld entries, then change
    # every withheld finite value without changing the observation mask.
    rejected = 0
    for start in range(0, len(w.t0), 256):
        block = w.take(slice(start, start + 256))
        future = ~(block.actuator_t < block.t0[:, None, None])
        rejected += int(future.sum())
        original = inputs(block, stats, trial)
        if original[2].numpy()[np.concatenate((future, future), axis=-1)].any():
            raise AssertionError("Future actuator or mask in restricted features")
        for replace in (
            np.where(np.isfinite(block.actuator_x), np.nan, 1e10),
            -block.actuator_x + 123.0,
        ):
            alt = block.take(slice(None))
            alt.actuator_x = np.where(future, replace, block.actuator_x)
            for x, y in zip(original, inputs(alt, stats, trial), strict=True):
                torch.testing.assert_close(x, y, rtol=0, atol=0)
    offset = (w.target_t[:, 0, 0] - w.t0) * 1000
    row = {
        "windows": len(w.t0),
        "observed_windows": int(w.profile_x_mask.any((1, 2)).sum()),
        "first_target_ms_from_cut_min_median_max": np.quantile(offset, [0, 0.5, 1]).tolist(),
        "first_target_before_cut": int((offset < -1e-5).sum()),
        "withheld_or_untimed_slots_checked": rejected,
        "features_exact_under_both_interventions": True,
        "controls": {},
    }
    for i, name in enumerate(CONTROLS):
        d = (w.actuator_t[..., i] - w.t0[:, None]) * 1000
        valid = np.isfinite(w.actuator_x[..., i])
        if not (np.isin((d < 0).sum(axis=1), [0, 20]).all() and (d[d < 0] <= -0.25 + 1e-7).all()):
            raise ValueError(f"{name}: unexpected time grid or ambiguous boundary")
        keep = valid & (d < 0)
        row["controls"][name] = {
            "windows_with_history": int(keep.any(axis=1).sum()),
            "windows_with_all_20": int((keep.sum(axis=1) == 20).sum()),
            "finite_before": int(keep.sum()),
            "finite_at_or_after": int((valid & (d >= 0)).sum()),
            "observed_range_ms": [float(d[valid].min()), float(d[valid].max())],
            "last_admitted_ms": float(d[keep].max()),
        }
    return row


def main():
    torch.set_num_threads(4)
    plan, arms = settings()
    audit, train, selection, report, cases = load_data()
    manifest = json.loads((DATA / "manifest.json").read_text())
    ids = manifest["train"] + manifest["val"]
    assert len(set(ids)) == 6998
    meta = {}
    for key, desc in zip(CONTROLS, MEANING, strict=True):
        counts = Counter()
        for sid in ids:
            path = RAW / f"{sid}.zarr" / key.replace("-", "/") / ".zattrs"
            if path.exists():
                attrs = json.loads(path.read_text())
                counts[tuple(attrs.get(k, "") for k in ("uda_name", "label", "units"))] += 1
        meta[key] = {
            "meaning": desc,
            "future_admitted": False,
            "stores_by_metadata": [
                {"uda_name": u, "label": label, "units": unit, "stores": n}
                for (u, label, unit), n in sorted(counts.items())
            ],
            "absent": len(ids) - sum(counts.values()),
        }
        if meta[key]["absent"] != audit["unit_counts"][key].get("absent", 0):
            raise ValueError("Actuator counts changed")
    result = {
        "benchmark": audit["benchmark"],
        "manifest_sha256": digest(DATA / "manifest.json"),
        "rule": "finite value and time strictly before t_cut; no future command verified as available",
        "signals": meta,
        "partitions": {},
        "exact_prediction_checks": {},
    }
    trial = arms["pastlocal"][1]
    for name, w in {
        "train": train,
        "selection": selection,
        "report": report,
        **{k: v[0] for k, v in cases.items()},
    }.items():
        result["partitions"][name] = census(w, audit["stats"], trial)
        print(name, len(w.t0), "both feature checks exact", flush=True)
    for name in plan["stages"]["past"]:
        kind, trial = arms[name]
        model, _ = initialize(kind, trial, plan["seeds"][0], "cpu")
        result["exact_prediction_checks"][name] = check_past(
            selection.take(slice(0, 256)), audit["stats"], trial, model, "cpu"
        )
    save_json(PUBLIC / "03-actuators.json", result)


if __name__ == "__main__":
    main()
