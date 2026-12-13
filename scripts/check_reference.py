"""Offline: check the full validation reference against pinned persistence and every saved forecast."""

import json
from pathlib import Path

import numpy as np

from tokop.data.full import ROOT, load_data
from tokop.data.source import digest, upstream
from tokop.data.tokamark import parity
from tokop.metrics.scores import score
from tokop.run import save_json


def main():
    upstream()
    audit, train, sel, report, _ = load_data()
    del train
    old = ROOT / "campaign"
    summary = json.loads((old / "summary.json").read_text())
    checks = {"parity": {}, "fits": {}}
    for name, w in (("selection", sel), ("report", report)):
        r = parity(w)
        if r["abs_difference"] > 1e-8:
            raise ValueError(name)
        checks["parity"][name] = r["abs_difference"]
        print("upstream", name, r, flush=True)
    for name in summary["report"]["nrmse"]:
        if name == "persistence":
            continue
        for i, s in enumerate(summary["seeds"]):
            key = f"{name}-{s}"
            path = old / key
            row = json.loads((path / "scores.json").read_text())
            for file, field in [("pred.npy", "prediction_sha256"), ("best.pt", "checkpoint_sha256")]:
                if digest(path / file) != row[field]:
                    raise ValueError(f"{key}: changed {file}")
            y = np.load(path / "pred.npy", mmap_mode="r")
            recalc = score(report, y, audit["stats"], evaluator_std=audit["evaluator_std"])
            expected = summary["report"]["nrmse_by_seed"][name][i]
            err = max(
                abs(recalc["nrmse"] - expected),
                max(abs(v - row["report"]["per_shot"][k]) for k, v in recalc["per_shot"].items()),
            )
            if err > 1e-8:
                raise ValueError(f"{key} mismatch: {err}")
            checks["fits"][key] = err
        print(name, len(checks["fits"]), max(checks["fits"].values()), flush=True)
    if len(checks["fits"]) != 60:
        raise ValueError("Incomplete original campaign")
    checks["summary_sha256"] = digest(old / "summary.json")
    save_json(Path("artifacts/followup/reference.json"), checks)


if __name__ == "__main__":
    main()
