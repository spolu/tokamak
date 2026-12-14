"""Count origin support on verified C2/D2 validation panels. Print aggregates only."""

import argparse
import json

import cd_data
import cd_review
import cd_scores
import cd_screen as screen
import numpy as np
import torch

from tokop.data.full import load_data
from tokop.data.source import digest
from tokop.metrics.scores import score

MASKS = ("confined", "physical", "shell")


def counts(routes, expected):
    """Native sites at the forecast origin, not intermediate tokens or future leads."""
    masks = {k: routes[k] for k in MASKS}
    if any(v.dtype != torch.bool or v.shape != expected.shape for v in masks.values()):
        raise ValueError("Invalid origin mask")
    if (
        not torch.equal(masks["physical"], expected)
        or (masks["shell"] & ~(masks["confined"] & expected)).any()
    ):
        raise ValueError("Unsupported physical route")
    return {k: {"windows": int(m.any(1).sum()), "sites": int(m.sum())} for k, m in masks.items()}


def unit_scores(report, values, si, audit, overall):
    """Split .3 and .1 identically. Only .1 uses the SI-dependent decoder."""
    if np.intersect1d(report.shot_id[si], report.shot_id[~si]).size:
        raise ValueError("Mixed units in one shot")
    result = {}
    for label, subset in (("unit_supported", si), ("unit_unspecified", ~si)):
        metrics = score(
            report.take(subset), values[subset], audit["stats"], evaluator_std=audit["evaluator_std"]
        )
        result[label] = {
            "shots": len(metrics["per_shot"]),
            "windows": int(subset.sum()),
            "nrmse": metrics["nrmse"],
        }
    mean = np.average(
        [v["nrmse"] for v in result.values()], weights=[v["shots"] for v in result.values()]
    )
    if abs(mean - overall) > 1e-10:
        raise ValueError("Unit subsets do not reproduce the matched all-shot score")
    return result


def coverage(step):
    root = screen.BASE
    sha = digest(screen.PLAN)
    marker = screen.b.read(root / f"verified-{step}.ready")
    if marker["plan"] != sha or marker["aggregates"] != cd_review.verify_outputs(step, sha):
        raise ValueError("Changed review")
    _, entries = cd_scores.verify_plan(root, step == 5)
    result = screen.b.read(root / f"scores-through-{step}.json")
    audit, train, selection, report, cases = load_data()
    del train, selection, cases
    if digest(cd_data.META) != screen.b.read(cd_data.PUBLIC)["diagnostics_sha256"]:
        raise ValueError("Changed unit support")
    metadata = screen.b.read(cd_data.META)
    si = torch.tensor([metadata[str(s)][1] for s in report.shot_id])
    expected = (si & (step != 3))[:, None].expand(-1, 120)
    out = {"plan_sha256": sha, "windows_per_fit": len(si), "sites_per_fit": expected.numel()}
    for arm in "CD":
        name = f"{arm}2.{step}"
        model = result["models"][name]
        rows = out[name] = []
        for i, seed in enumerate(screen.SEEDS):
            folder = entries[f"{name}-{seed}"][0]
            panel = folder / "panel.pt"
            if digest(panel) != model["auxiliary_sha256"][i]:
                raise ValueError("Changed panel")
            routes = torch.load(panel, map_location="cpu", weights_only=True)["routes"]
            row = counts(routes, expected)
            saved = model["routing"][i]
            if (
                any(saved[k + "_sites"] != row[k]["sites"] for k in MASKS)
                or saved["shell_windows"] != row["shell"]["windows"]
            ):
                raise ValueError("Route totals disagree")
            if step in (3, 1):
                pred = folder / "pred.npy"
                if digest(pred) != model["prediction_sha256"][i]:
                    raise ValueError("Changed predictions")
                values = np.load(pred, mmap_mode="r")[: len(si)]
                row.update(unit_scores(report, values, si.numpy(), audit, model["report"]["by_seed"][i]))
            rows.append({"seed": seed, **row})
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", type=int, choices=screen.cp.cd.ORDER[2:])
    torch.set_num_threads(3)
    print(json.dumps(coverage(parser.parse_args().step), allow_nan=False, indent=2))
