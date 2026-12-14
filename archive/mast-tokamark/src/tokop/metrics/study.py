"""Frozen 1,000-shot replay experiment. Never use selection shots as new observations."""

import argparse
import json
from pathlib import Path

import numpy as np

from tokop.cli.scale import SEEDS, average_seeds
from tokop.data.source import digest
from tokop.data.tokamark import prepared
from tokop.data.windows import disjoint
from tokop.metrics.diagnostics import load_predictions
from tokop.metrics.scores import paired
from tokop.models.operator import ABLATIONS
from tokop.run import load_model, save_json

ROOT = Path("artifacts/runs/scale1000")
OUT = Path("artifacts/scale1000")
MIXERS = ("local", "attention", "fno")
MODELS = (*MIXERS, "cnn_lstm")


class Study:
    def __init__(self, *, ablations=False):
        self.runs = ROOT / "ablations" if ablations else ROOT
        self.out = OUT / "ablations" if ablations else OUT
        self.val, self.stats, cohort = prepared("val", source=ROOT / "data")
        manifest = json.loads((ROOT / "data/manifest.json").read_text())
        pilot, _, pilot_cohort = prepared("val")
        self.selection = {}
        for seed in SEEDS:
            meta = json.loads((self.runs / f"seed-{seed}" / "summary.json").read_text())
            if meta["evaluation"] != cohort or meta["added_parity"]["abs_difference"] >= 1e-4:
                raise ValueError("Mismatched validation cohort or scorer")
            if (
                meta["selection"]["val_sha256"] != pilot_cohort["val_sha256"]
                or meta["selection_shots"] != np.unique(pilot.shot_id).tolist()
                or len(meta["selection_shots"]) != 16
                or meta["added_parity"]["val_windows"] != 840
            ):
                raise ValueError("Unexpected validation coverage")
            disjoint(manifest["train"], meta["selection_shots"], meta["added_shots"])
            if sorted(meta["selection_shots"] + meta["added_shots"]) != sorted(manifest["val"]):
                raise ValueError("Invalid validation partition")
            if self.selection and meta["added_shots"] != self.selection[SEEDS[0]]["added_shots"]:
                raise ValueError("Different evaluation shots across seeds")
            self.selection[seed] = meta
        self.ids = self.selection[SEEDS[0]]["added_shots"]
        self.added = np.isin(self.val.shot_id, self.ids)
        self.windows = self.val.take(self.added)
        if len(self.ids) != 84 or len(set(self.windows.shot_id)) != 84:
            raise ValueError("Expected 84 additional validation shots")

    def model(self, seed, name):
        path = ROOT / "fits" / f"{name}-1000-{seed}-benchmark_replay" / "best.pt"
        meta = self.selection[seed]
        if digest(path) != meta["checkpoints"][name]["checkpoint_sha256"]:
            raise ValueError(f"Checkpoint changed: {path}")
        model, ckpt = load_model(path, "cpu")
        cfg = ckpt["config"]
        if (
            ckpt["model"] != name
            or ckpt["seed"] != seed
            or ckpt["stats"] != self.stats
            or ckpt["cohort"] != meta["selection"]
            or cfg["protocol"] != "benchmark_replay"
            or cfg["zero_actuators"]
        ):
            raise ValueError("Wrong checkpoint or protocol")
        return model.eval().requires_grad_(False)

    def predictions(self, seed, name):
        path = self.runs / f"seed-{seed}" / name
        metrics = json.loads((path / "metrics.json").read_text())
        if metrics["cohort"] != self.selection[seed]["evaluation"]:
            raise ValueError("Wrong prediction cohort")
        if (
            metrics["checkpoint_sha256"]
            != self.selection[seed]["checkpoints"][name]["checkpoint_sha256"]
        ):
            raise ValueError("Wrong prediction checkpoint")
        pred = load_predictions(path, self.val)[self.added]
        if not np.isfinite(pred).all():
            raise ValueError("Non-finite predictions")
        return pred


def mode_checks(replicates):
    """Exploratory: can the smallest non-DC spectral model beat wider local controls?"""
    scores = [seed["added"] for seed in replicates.values()]
    ids = scores[0]["fno4"]

    def mean(name):
        return {sid: float(np.mean([s[name][sid] for s in scores])) for sid in ids}

    return {
        f"fno4 minus {name}": paired(mean("fno4"), mean(name))
        for name in ("local", "dilated", "fno1", "fno24")
    }


def snapshot(ablations):
    """Check all seeds before publishing aggregate scores, source hashes and fit curves."""
    study = Study(ablations=ablations)
    names = (*ABLATIONS, "local", "fno") if ablations else MODELS
    replicates, fits = {}, {}
    config = None
    for seed, meta in study.selection.items():
        scores = json.loads((study.runs / f"seed-{seed}/per_shot.json").read_text())
        if set(scores["added"]) != {"persistence", "mean", *names}:
            raise ValueError("Wrong suite")
        if any(set(shots) != set(map(str, study.ids)) for shots in scores["added"].values()):
            raise ValueError("Wrong shot IDs")
        if ablations:
            ref = json.loads((ROOT / f"seed-{seed}/per_shot.json").read_text())
            for key, group in scores.items():
                for name in ("local", "fno", "persistence"):
                    actual = group[name]
                    np.testing.assert_allclose(
                        list(actual.values()), [ref[key][name][s] for s in actual], rtol=0, atol=1e-6
                    )
        replicates[seed] = scores
        fits[seed] = {}
        for name in names:
            study.model(seed, name)  # includes checkpoint hash verification
            path = ROOT / "fits" / f"{name}-1000-{seed}-benchmark_replay"
            fit = json.loads((path / "training.json").read_text())
            curve = json.loads((path / "curve.json").read_text())
            if config is None:
                config = fit["config"]
            if (
                fit["config"] != config
                or len(curve) != config["epochs"]
                or fit["train_windows"] != 10000
            ):
                raise ValueError("Unequal training budget")
            fits[seed][name] = {
                **meta["checkpoints"][name],
                "parameters": fit["parameters"],
                "resources": fit["resources"],
                "train_loss": [r["train_loss"] for r in curve],
                "selection_nrmse": [r["val_nrmse"] for r in curve],
            }
    summary = json.loads((study.runs / "summary.json").read_text())
    if summary["seeds"] != list(SEEDS) or any(
        summary[k] != average_seeds([s[k] for s in replicates.values()])
        for k in ("all", "added", "observed_added")
    ):
        raise ValueError("Stale sweep summary")
    if ablations:
        summary["exploratory_mode_checks_added"] = mode_checks(replicates)
    first = study.selection[SEEDS[0]]
    save_json(
        study.out / "summary.json",
        {
            **summary,
            "config": config,
            "added_parity": first["added_parity"],
            "selection_shots": first["selection_shots"],
            "observed_added_windows": first["observed_added_windows"],
        },
    )
    save_json(study.out / "fits.json", fits)
    save_json(
        study.out / "per_shot.json", {seed: scores["added"] for seed, scores in replicates.items()}
    )
    print(study.out, summary["added"]["nrmse"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ablations", action="store_true")
    snapshot(parser.parse_args().ablations)
