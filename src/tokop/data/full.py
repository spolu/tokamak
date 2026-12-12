"""Prepare private train/validation tensors. The GPU runner needs no raw stores or upstream checkout."""

import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import yaml
from filelock import FileLock

from tokop.data.source import BENCHMARK, digest
from tokop.data.tokamark import audit, membership, parity, prepared
from tokop.data.windows import PROFILES, Windows, disjoint, normalization
from tokop.metrics.pulses import RULES, band, scan_shots
from tokop.metrics.scores import baseline, score
from tokop.run import save_json

ROOT = Path("artifacts/runs/full")
DATA = ROOT / "data"
REPORT = Path("artifacts/full")
SELECTION = 100  # entire previously inspected validation prefix, not just the first 16
KINDS = ("isolated", "sustained")


def partition(val, selection_ids):
    mask = np.isin(val.shot_id, selection_ids)
    if set(val.shot_id[mask]) != set(selection_ids) or mask.all():
        raise ValueError("Invalid selection/report partition")
    return val.take(mask), val.take(~mask)


def validate_ids(train, val, manifest):
    disjoint(manifest["train"], manifest["val"])
    for key, w in (("train", train), ("val", val)):
        coverage = manifest[key + "_audit"]["eligible_windows"]
        expected = np.repeat(manifest[key], [min(10, coverage[str(i)]) for i in manifest[key]])
        np.testing.assert_array_equal(w.shot_id, expected)
        if not w.target_mask.any((1, 2)).all():
            raise ValueError(f"Window without labels for both signals in {key}")


def check_parity(w, stats, scales):
    result = parity(w)
    for name in ("persistence", "mean"):
        pred = baseline(w, stats, name)
        portable = score(w, pred, stats, evaluator_std=scales)
        official = score(w, pred, stats, official=True)
        np.testing.assert_allclose(
            [portable["per_shot"][k] for k in official["per_shot"]],
            list(official["per_shot"].values()),
            atol=1e-8,
            rtol=0,
        )
        np.testing.assert_allclose(portable["nrmse"], result[name], atol=1e-8, rtol=0)
    return result


def pulse_audit(ids, campaigns, hashes, cfg, *, export=None):
    eligible, audit = scan_shots(ids, campaigns, hashes, cfg)
    for kind in KINDS:
        pairs = eligible[kind]
        row = audit["screen"][kind]
        row.update(ambiguous=0, scorable_shots=0)
        if not pairs:
            continue
        windows = Windows.concat([w for w, _ in pairs])
        history = np.stack([h for _, h in pairs])
        coords = windows.channel_coords[0]
        if not np.allclose(windows.channel_coords, coords) or len(set(windows.shot_id)) != len(pairs):
            raise ValueError("Need a common grid and independent shots")
        complete = np.isfinite(band(windows.target_y[..., 0], coords, cfg)).all(1)
        row.update(ambiguous=int((~complete).sum()), scorable_shots=int(complete.sum()))
        # Only export frozen report cases. Never pick a replacement after seeing missing labels.
        if export is not None and complete.any():
            np.savez_compressed(
                export / f"{kind}.npz", history=history[complete], **vars(windows.take(complete))
            )
    return audit


def prepare():
    with FileLock(ROOT / "prepare.lock", timeout=0):
        if not (DATA / "manifest.json").exists():
            audit(5641, 1357, 50, destination=DATA, full=True)
        manifest = json.loads((DATA / "manifest.json").read_text())
        train, stats, _ = prepared("train", source=DATA)
        val, _, _ = prepared("val", source=DATA)
        splits, campaigns = membership()
        for key in ("train", "val"):
            if manifest[key] != splits[key]:
                raise ValueError(f"Unexpected {key} membership")
        validate_ids(train, val, manifest)
        stores = sha256(json.dumps(manifest["store_sha256"], sort_keys=True).encode()).hexdigest()
        prior = REPORT / "audit.json"
        if prior.exists() and json.loads(prior.read_text())["stores_sha256"] != stores:
            raise ValueError("Full raw store hashes changed; investigate before replacing the audit")
        selection_ids = splits["val"][:SELECTION]
        previous = json.loads(Path("artifacts/scale1000/manifest.json").read_text())
        if previous["val"] != selection_ids or previous["train"] != splits["train"][:1000]:
            raise ValueError("Changed pilot prefixes")
        selection, report = partition(val, selection_ids)
        del val
        from tokamark.tasks import get_signals_metadata

        _, scales = normalization(get_signals_metadata(), PROFILES)
        summary = {
            "benchmark": BENCHMARK,
            "manifest_sha256": digest(DATA / "manifest.json"),
            "stores_sha256": stores,
            "stats": stats,
            "evaluator_std": scales.tolist(),
            "selection_ids": selection_ids,
            "train_shots": len(set(train.shot_id)),
            "train_windows": len(train.shot_id),
            "cache_bytes": manifest["cache_bytes"],
            "unit_counts": manifest["verified_store_units"],
            "eligible_windows": {
                key: sum(manifest[key + "_audit"]["eligible_windows"].values())
                for key in ("train", "val")
            },
            "selection": check_parity(selection, stats, scales),
            "report": check_parity(report, stats, scales),
            "protocol_sha256": digest(RULES),
        }
        print("Selection and report parity:", summary["selection"], summary["report"], flush=True)
        del train, selection, report
        cfg = yaml.safe_load(RULES.read_text())
        pulses = {}
        for label, ids in (
            ("selection", selection_ids),
            ("report", splits["val"][SELECTION:]),
            ("train", splits["train"]),
        ):
            print("Scanning", label, flush=True)
            pulses[label] = pulse_audit(
                ids, campaigns, manifest["store_sha256"], cfg, export=DATA if label == "report" else None
            )
            print(label, pulses[label]["screen"], flush=True)
        summary["pulses"] = pulses
        files = ["train.npz", "val.npz"] + [
            f"{kind}.npz" for kind in KINDS if pulses["report"]["screen"][kind]["scorable_shots"]
        ]
        summary["sha256"] = {name: digest(DATA / name) for name in files}
        save_json(REPORT / "audit.json", summary)
        print("Ready:", REPORT / "audit.json", flush=True)


def load_data(data=DATA, report=REPORT):
    """Offline preflight, including the transferred arrays and the frozen selection/report split."""
    audit = json.loads((report / "audit.json").read_text())
    path = data / "manifest.json"
    if (
        digest(path) != audit["manifest_sha256"]
        or digest(RULES) != audit["protocol_sha256"]
        or audit["benchmark"] != BENCHMARK
    ):
        raise ValueError("Wrong data or pulse protocol")
    manifest = json.loads(path.read_text())
    for name, sha in audit["sha256"].items():
        if digest(data / name) != sha:
            raise ValueError(f"Changed data: {name}")
    if any(
        manifest[key + "_audit"]["sha256"] != audit["sha256"][key + ".npz"] for key in ("train", "val")
    ):
        raise ValueError("Mismatched audit files")
    train, val = (Windows.load(data / f"{s}.npz") for s in ("train", "val"))
    validate_ids(train, val, manifest)
    sizes = len(manifest["train"]), len(manifest["val"])
    if sizes != (5641, 1357) or manifest["val"][:SELECTION] != audit["selection_ids"]:
        raise ValueError("Unexpected split")
    selection, evaluation = partition(val, audit["selection_ids"])
    for key, w in (("selection", selection), ("report", evaluation)):
        pred = baseline(w, audit["stats"], "persistence")
        result = score(w, pred, audit["stats"], evaluator_std=audit["evaluator_std"])
        if not abs(result["nrmse"] - audit[key]["upstream_persistence"]) < 1e-8:
            raise ValueError(f"{key} persistence parity failed")
    cases = {}
    for kind in KINDS:
        count = audit["pulses"]["report"]["screen"][kind]["scorable_shots"]
        if count:
            with np.load(data / f"{kind}.npz", allow_pickle=False) as arrays:
                w = Windows(**{k: arrays[k] for k in arrays.files if k != "history"})
                if (
                    len(w.shot_id) != count
                    or len(set(w.shot_id)) != count
                    or not set(w.shot_id) <= set(manifest["val"][SELECTION:])
                ):
                    raise ValueError("Invalid pulse cohort")
                cases[kind] = w, arrays["history"]
    return audit, train, selection, evaluation, cases
