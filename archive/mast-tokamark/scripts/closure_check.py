"""Experiment 4: audit the real-data gate, then test identifiable closures on synthetic data only."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from torch import nn

from tokop.data.full import DATA, REPORT
from tokop.data.source import STATS_FILE, UPSTREAM, digest, upstream
from tokop.physics.balance import DT, advance, inventories, profiles
from tokop.run import save_json

CONFIG = Path("configs/followup.yaml")
SETTINGS = yaml.safe_load(CONFIG.read_text())["contrasts"]["manufacture"]
CELLS = SETTINGS["cells"]
DISTANCE = SETTINGS["distance"]
DTYPE = torch.float64
SCALE = torch.tensor([500.0, 2e19], dtype=DTYPE)
TRUTH = torch.tensor([1.0, 2.0], dtype=DTYPE)
VOLUME = 0.04 + 0.08 * (torch.arange(CELLS, dtype=DTYPE) + 0.5) / CELLS


def gate():
    """Only catalog metadata and audited train/validation membership; do not infer missing physics."""
    upstream()
    audit = json.loads((REPORT / "audit.json").read_text())
    manifest_path = DATA / "manifest.json"
    if digest(manifest_path) != audit["manifest_sha256"]:
        raise ValueError("Changed membership")
    manifest = json.loads(manifest_path.read_text())
    ids = manifest["train"] + manifest["val"]
    base = UPSTREAM / "src/MAST_tools/metadata"
    avail = pd.read_csv(base / "signal_availability.csv").set_index("shot_id")
    stats = pd.read_csv(UPSTREAM / STATS_FILE, usecols=["shot_id", "variable", "mean"])
    stats = stats[stats.shot_id.isin(ids)]
    if not avail.index.is_unique or stats.shot_id.nunique() != len(ids):
        raise ValueError("Ambiguous coverage")
    source = yaml.safe_load((base / "dict_sources_with_signals.yaml").read_text())
    avail = avail.reindex(ids)
    return {
        "status": "blocked_real_closure",
        "benchmark": audit["benchmark"],
        "shots": len(ids),
        "catalog_rows": int(avail.notna().any(axis=1).sum()),
        "catalog_true": {
            k: int(avail[k].eq(True).sum())
            for k in (
                "equilibrium-psi",
                "summary-power_radiated",
                "summary-power_nbi",
                "charge_exchange-t_i",
            )
        },
        "finite_shot_stats": {
            k: int(stats.loc[(stats.variable == k) & np.isfinite(stats["mean"]), "shot_id"].nunique())
            for k in (
                "equilibrium-psi",
                "equilibrium-lcfs_r",
                "summary-power_nbi",
                "gas_injection-total_injected",
            )
        },
        "units": audit["unit_counts"],
        "catalog_sha256": digest(base / "dict_sources_with_signals.yaml"),
        "catalog_sources": list(source),
        "missing_validation": [
            "time-aligned shell volumes and diagnostic projection",
            "consistent density units",
            "particle fueling by shell",
            "electron deposition by shell",
            "exchange, radiation distribution and boundary losses",
        ],
    }


def samples(seed):
    """Fixed volume grid. Known particle/heat forcing, varied initial states and damping at the edge."""
    count = SETTINGS["train"] + SETTINGS["holdout"]
    rng = torch.Generator().manual_seed(seed)

    def rand():
        return torch.rand(count, 1, generator=rng, dtype=DTYPE)

    r = (torch.arange(CELLS, dtype=DTYPE) + 0.5) / CELLS
    temp = (400 + 600 * rand()) * (1 - 0.65 * r**2) + 180 * torch.exp(
        -(((r - 0.1 - 0.8 * rand()) / 0.12) ** 2)
    )
    dens = (
        1.6 + 1.6 * rand() - 0.9 * r**2 + 0.35 * torch.exp(-(((r - 0.2 - 0.55 * rand()) / 0.08) ** 2))
    ) * 1e19
    state = inventories(torch.stack((temp, dens), -1), VOLUME)
    source = torch.zeros(count, 10, CELLS, 2, dtype=DTYPE)
    source[:, :4, :, 1] = (
        (3e3 + 2e4 * rand()) * torch.exp(-(((r - 0.15 - 0.65 * rand()) / 0.06) ** 2))
    )[:, None]
    source[:, :6, :, 0] = ((1 + 4 * rand()) * 1e18 * torch.exp(-(((r - 0.8) / 0.08) ** 2)))[:, None]
    outer = torch.cat((rand() * 1e18, rand() * 300.0), -1)
    return state, source, outer


def kernel(global_context):
    cells = torch.arange(CELLS)[None, :]
    face = torch.arange(CELLS - 1)[:, None] + 0.5
    dist = abs(face - cells)
    w = (dist >= DISTANCE if global_context else dist <= 0.5).to(DTYPE)
    return w / w.sum(1, keepdim=True)


def roll(data, d, b, weights):
    state, source, outer = data
    steps, flows = [], []
    limited = 0
    for net in source.unbind(1):
        u = state / VOLUME[:, None]
        # The same two trainable coefficients per conserved species. Only context differs.
        context = torch.tanh(2 * ((weights @ u) / state.new_tensor([2e19, 2400.0]) - 1))
        flow = (u[:, :-1] - u[:, 1:]) * d * (1 + b * context)
        state, count = advance(state, flow, net, outer)
        limited += int(count)
        steps.append(state)
        flows.append(flow)
    return torch.stack(steps, 1), torch.stack(flows, 1), limited


def compare(seed, law, candidate):
    raw = samples(seed)
    split = SETTINGS["train"]
    train = tuple(x[:split] for x in raw)
    test = tuple(x[split:] for x in raw)
    strength = TRUTH.new_tensor([0.45, 0.65]) if law == "distant" else torch.zeros_like(TRUTH)
    target, real_flow, nt = roll(raw, TRUTH, strength, kernel(law == "distant"))
    physical = profiles(target, VOLUME)
    # No face labels in the fit. Noise-free synthetic shell profiles only.
    w = kernel(candidate == "global")
    starts = [fit(train, physical[:split], w, x) for x in (-0.5, 0.0, 0.5)]
    _, theta = min(starts, key=lambda x: x[0])
    return measure(test, physical[split:], real_flow[split:], seed, law, candidate, w, theta, nt)


def fit(train, target_profiles, w, start):
    theta = nn.Parameter(torch.tensor([[0.0, 0.0], [start, start]], dtype=DTYPE))
    opt = torch.optim.LBFGS(
        [theta], max_iter=60, line_search_fn="strong_wolfe", tolerance_grad=1e-11, tolerance_change=1e-15
    )

    def loss():
        opt.zero_grad()
        states, _, _ = roll(train, 3.5 * theta[0].sigmoid(), theta[1].tanh(), w)
        err = ((profiles(states, VOLUME) - target_profiles) / SCALE).square().mean() * 1e5
        err.backward()
        if not torch.isfinite(theta.grad).all():
            raise ValueError("Nonfinite gradient")
        return err

    opt.step(loss)
    return float(loss().detach()), theta.detach()


def measure(test, target_profiles, truth, seed, law, candidate, w, theta, nt):
    with torch.no_grad():
        d, b = 3.5 * theta[0].sigmoid(), theta[1].tanh()
        states, flow, n = roll(test, d, b, w)
        initial, source, outer = test
        expected = initial.sum(-2)[:, None] + DT * (source.sum(-2) - outer[:, None]).cumsum(1)
        balance = ((states.sum(-2) - expected) / expected).abs().max()
        if not torch.isfinite(states).all() or states.min() <= 0 or balance > 1e-10 or n + nt:
            raise ValueError("Invalid balance or intervention on benchmark")
        err = (profiles(states, VOLUME) - target_profiles) / SCALE
        flow_err = ((flow - truth).square().sum((0, 1, 2)) / truth.square().sum((0, 1, 2))).sqrt()
        return {
            "seed": seed,
            "law": law,
            "candidate": candidate,
            "D": d.tolist(),
            "modulation": b.tolist(),
            "normalized_profile_rmse": float(err.square().mean().sqrt()),
            "relative_flow_l2": flow_err.tolist(),
            "max_relative_drift": float(balance),
            "limited_faces": n,
            "held_out": len(states),
        }


def main():
    torch.set_num_threads(2)
    out = Path("artifacts/followup")
    coverage = gate()
    print("MAST readiness:", coverage, flush=True)
    save_json(out / "04-readiness.json", coverage)
    rows = []
    for seed in SETTINGS["seeds"]:
        for law in ("local", "distant"):
            for candidate in ("local", "global"):
                rows.append(compare(seed, law, candidate))
                print(rows[-1], flush=True)
    save_json(
        out / "04-manufactured.json",
        {
            "type": "manufactured; NOT measured MAST fluxes",
            "config": SETTINGS,
            "code_sha256": digest(Path(__file__)),
            "results": rows,
        },
    )


if __name__ == "__main__":
    main()
