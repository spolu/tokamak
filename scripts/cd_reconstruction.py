"""Offline C2/D2 measurement and equilibrium reconstruction on matched M-1 panels."""

import argparse
import os

import cd_plan as cp
import cd_scores as scores
import m_reconstruction as recon
import numpy as np
import torch

from tokop.cli.budget import atomic_json
from tokop.data.full import load_data
from tokop.data.source import digest


def fields(ids, models, contrasts):
    """Report closure unconditionally. Only compare distances on joint successes."""
    if any(
        v.ndim != 3
        or v.shape[0] != len(ids)
        or v.shape[2] != 4
        or v.shape[1] not in (1, 5)
        or not np.isfinite(v[:, :, :3]).all()
        or np.isinf(v[:, :, 3]).any()
        for v in models.values()
    ):
        raise ValueError("Invalid equilibrium scores")
    closed = {name: np.isfinite(v[:, :, 3]) for name, v in models.items()}
    supports = {"all": list(models), "neural": [k for k in models if k not in ("mean", "ridge")]}
    supports.update({"-".join(pair): pair for pair in contrasts})
    distances = {}
    for cohort, names in supports.items():
        mask = np.logical_and.reduce([closed[k].all(1) for k in names])
        distances[cohort] = {k: recon.reduce_shots(ids[mask], models[k][mask, :, 3]) for k in names}
    summary = {}
    for name, v in models.items():
        row = {
            key: recon.reduce_shots(ids, v[:, :, i])
            for i, key in enumerate(("field", "gradient", "axis_cm"))
        }
        row.update(
            closed_fraction=float(closed[name].mean()), failed_by_seed=(~closed[name]).sum(0).tolist()
        )
        summary[name] = row
    return {"estimates": summary, "common_boundary_cm": distances}


def run(base, through):
    torch.set_num_threads(4)
    stages = cp.cd.ORDER[: cp.cd.ORDER.index(through) + 1]
    _, mapping = scores.verify_plan(base, stages == cp.cd.ORDER)
    previous = scores.old.verify_plan(final=True)
    names = ["C1", "D1", *(f"{a}2.{s}" for s in stages for a in "CD")]
    source = recon.linear.TRAIN / "linear-moments.npz"
    if digest(source) != recon.MOMENTS:
        raise ValueError("Changed ridge moments")
    mean, weights = recon.linear.load(source)
    audit, train, selection, w, cases = load_data()
    del train, selection, cases
    stats = cp.b.training_stats()
    data = cp.b.load(w, "report", audit["stats"], stats, "cpu")
    eq = recon.Equilibria(data, w.shot_id, stats)
    baseline = recon.linear.features(data.inputs.sensors.numpy()[eq.valid, -1]) @ weights
    models = {
        "mean": [eq.evaluate(np.broadcast_to(mean, baseline.shape))],
        "ridge": [eq.evaluate(baseline)],
    }
    panels, hashes = {}, {}
    for seed in cp.SEEDS:
        matches = set()
        estimates = {}
        for name in names:
            key = f"{name}-{seed}"
            entry = previous[f"{name[0]}-P-{seed}"] if len(name) == 2 else mapping[key]
            identity, aux, hashes[key] = recon.verified_panel(entry, data)
            matches.add(identity)
            if len(matches) != 1:
                raise ValueError("Unmatched reconstruction panels")
            physical = (
                aux["field_codes"].numpy()[eq.valid, -1].astype(float) * stats["std"] + stats["mean"]
            )
            models.setdefault(name, []).append(eq.evaluate(physical))
            estimates[name] = {k: aux[k].numpy() for k in ("profiles", "sensors")}
            print("Scored", key, flush=True)
        results = panels[str(seed)] = {}
        for key, y, groups, ids, refs in recon.measurement_data(data.inputs, aux, w.shot_id):
            for method, pred in (refs | {k: v[key] for k, v in estimates.items()}).items():
                results.setdefault(method, {}).update(recon.measurement_errors(pred, y, groups, ids))
        if any(set(results[k]) != set(recon.LABELS) for k in (*names, "last")) or set(
            results["spatial"]
        ) != set(recon.LABELS[:2]):
            raise ValueError("Incomplete measurements")
    tables = fields(eq.shot, {k: np.stack(v, axis=1) for k, v in models.items()}, scores.pairs(stages))
    result = {
        "seeds": list(cp.SEEDS),
        "stages": list(stages),
        "plan_sha256": digest(base / "plan.json"),
        "reference_sha256": recon.MOMENTS,
        "auxiliary_sha256": hashes,
        "labeled_origins": len(eq.shot),
        "measurements": panels,
        "equilibrium": tables,
    }
    atomic_json(base / f"reconstruction-through-{through}.json", result)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--through", type=int, choices=cp.cd.ORDER, default=5)
    args = parser.parse_args()
    (path,) = cp.BASE.glob("[0-9]*/plan.json")
    run(path.parent, args.through)
