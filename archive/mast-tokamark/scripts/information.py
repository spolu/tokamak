"""Frozen input contracts for actuator and history screens. No target arrays in features."""

import json
from pathlib import Path

import numpy as np
import torch
import yaml
from torch import nn

from tokop.cli.campaign import settings
from tokop.data.full import REPORT
from tokop.data.source import digest
from tokop.data.windows import CONTROLS, PROFILES, ForecastInputs, features, normalization
from tokop.models.operator import Operator

PLAN = Path("configs/information.yaml")
HISTORY = Path("artifacts/runs/next/history")
AUDIT = Path("artifacts/next/07-history.json")
FUTURE = {"past": (), "beam": (2,), "targets": (0, 1), "nobeam": (0, 1, 3), "replay": (0, 1, 2, 3)}


def arms(stage):
    plan = yaml.safe_load(PLAN.read_text())
    reference = settings(Path(plan["reference"]))
    architectures = reference["models"].copy()
    architectures["dilated"] = {**architectures["local"], "kind": "dilated"}
    spec = plan["stages"][stage]
    result = {}
    for length in spec["frames"]:
        for future in spec["future"]:
            for name in spec["architectures"]:
                arch = architectures[name].copy()
                label = (future if stage == "actuator" else f"h{length}") + name
                result[label] = {
                    **reference["training"],
                    "protocol": stage,
                    "future": future,
                    "frames": length,
                    "kind": arch.pop("kind"),
                    "architecture": arch,
                }
    return plan, result


def load_history(split, w):
    meta = json.loads(AUDIT.read_text())
    path = HISTORY / f"{split}.npz"
    if (
        digest(REPORT / "audit.json") != meta["audit_sha256"]
        or digest(path) != meta["splits"][split]["sha256"]
    ):
        raise ValueError("Wrong histories or benchmark")
    with np.load(path, allow_pickle=False) as data:
        np.testing.assert_array_equal(w.shot_id, data["shot"])
        np.testing.assert_array_equal(w.profile_t, data["origin"])
        h = data["history"]
    np.testing.assert_array_equal(h[:, -1], w.profile_x)
    return h


def future_mask(w, contract):
    if CONTROLS != (
        "pulse_schedule-i_plasma",
        "pulse_schedule-n_e_line",
        "summary-power_nbi",
        "gas_injection-total_injected",
    ):
        raise ValueError("Changed actuator order")
    admitted = np.isin(np.arange(4), FUTURE[contract])
    return np.isfinite(w.actuator_t) & ((w.actuator_t < w.t0[:, None, None]) | admitted)


def prepare_inputs(w, stats, cfg, h=None):
    """Fixed chronology. The latest profile anchors the rollout, never a future label."""
    w = ForecastInputs.from_mapping(vars(w))
    w.actuator_x = np.where(future_mask(w, cfg["future"]), w.actuator_x, np.nan)
    x, mask, control, r = features(w, stats, "benchmark_replay")
    n = cfg["frames"]
    if cfg["protocol"] == "actuator":
        if h is not None or n != 1:
            raise ValueError("No extended history for actuator arms")
        return x, mask, control, r
    if (
        cfg["protocol"] != "memory"
        or cfg["future"] != "past"
        or n not in (1, 3, 6, 10)
        or h is None
        or h.shape != (len(w.t0), 10, 120, 2)
    ):
        raise ValueError("Wrong temporal contract")
    np.testing.assert_array_equal(h[:, -1], w.profile_x)
    # [latest mask, oldest value pair, oldest mask pair, ..., preceding value and mask].
    context = torch.zeros((len(w.t0), 120, 38), dtype=x.dtype)
    context[:, :, :2] = mask
    mean, std = normalization(stats, PROFILES)
    for lag in range(1, n):
        older = h[:, -1 - lag]
        valid = np.isfinite(older)
        offset = 2 + 4 * (9 - lag)
        context[:, :, offset : offset + 2] = torch.from_numpy(np.where(valid, (older - mean) / std, 0))
        context[:, :, offset + 2 : offset + 4] = torch.from_numpy(valid)
    return x, context, control, r


def build(cfg):
    """Widen the pointwise lift, not the mixer. Initially ignores all older samples."""
    model = Operator(cfg["kind"], **cfg["architecture"])
    if cfg["protocol"] == "memory":
        old = model.step.lift
        layer = nn.Linear(old.in_features + 36, old.out_features)
        with torch.no_grad():
            # Step.forward concatenates (current state, confidence/context, radius, controls).
            layer.weight.zero_()
            layer.weight[:, :4].copy_(old.weight[:, :4])
            layer.weight[:, 40:].copy_(old.weight[:, 4:])
            layer.bias.copy_(old.bias)
        model.step.lift = layer
    elif cfg["protocol"] != "actuator":
        raise ValueError("Unknown screen")
    return model


def perturb(w, cfg, h):
    changed = ForecastInputs.from_mapping(vars(w))
    keep = future_mask(w, cfg["future"])
    changed.actuator_x = np.where(keep, w.actuator_x, np.where(np.isfinite(w.actuator_x), np.nan, 1e15))
    older = None
    if h is not None:
        older = h.copy()
        excluded = older[:, : 10 - cfg["frames"]]
        excluded[:] = np.where(np.isfinite(excluded), np.nan, 1e25)
    return changed, older


@torch.no_grad()
def invariant(w, stats, cfg, h=None, *, model=None, device="cpu"):
    modified, older = perturb(w, cfg, h)
    original = prepare_inputs(w, stats, cfg, h)
    altered = prepare_inputs(modified, stats, cfg, older)
    for a, b in zip(original, altered, strict=True):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    if model is not None:
        model.eval()
        outputs = [model(*(t.to(device) for t in group)) for group in (original, altered)]
        torch.testing.assert_close(*outputs, rtol=0, atol=0)
    return original


def audit_controls(w, stats):
    """Cross-check each column against archived feature builders, not just self-consistency."""
    counts = {k: 0 for k in FUTURE}
    for start in range(0, len(w.t0), 512):
        sub = w.take(slice(start, start + 512))
        past = features(sub, stats, "command_only")[2]
        replay = features(sub, stats, "benchmark_replay")[2]
        for name, columns in FUTURE.items():
            cfg = {"protocol": "actuator", "frames": 1, "future": name}
            controls = invariant(sub, stats, cfg)[2]
            expected = past.clone()
            for j in columns:
                expected[:, :, [j, j + 4]] = replay[:, :, [j, j + 4]]
            torch.testing.assert_close(controls, expected, rtol=0, atol=0)
            counts[name] += int((controls[:, :, 4:] - past[:, :, 4:]).sum().item())
    return counts


if __name__ == "__main__":
    from tokop.cli.budget import atomic_json
    from tokop.data.full import load_data

    torch.set_num_threads(4)
    audit, train, selection, report, cases = load_data()
    stats = audit["stats"]
    result = {
        "script_sha256": digest(Path(__file__)),
        "plan_sha256": digest(PLAN),
        "audit_sha256": digest(REPORT / "audit.json"),
        "added_observed_entries": {},
        "parameters": {},
    }
    for name, w in {
        "train": train,
        "selection": selection,
        "report": report,
        **{k: v[0] for k, v in cases.items()},
    }.items():
        result["added_observed_entries"][name] = audit_controls(w, stats)
        print(name, result["added_observed_entries"][name], flush=True)
    for stage in ("actuator", "memory"):
        plan, configs = arms(stage)
        sample = selection.take(slice(0, 64))
        h = load_history("selection", selection)[:64] if stage == "memory" else None
        for key, cfg in configs.items():
            torch.manual_seed(plan["seeds"][0])
            model = build(cfg)
            invariant(sample, stats, cfg, h, model=model)
            result["parameters"][key] = sum(p.numel() for p in model.parameters())
        print(stage, len(configs), "CPU prediction checks passed", flush=True)
    result["selection_prediction_checks_per_arm"] = len(sample.t0)
    atomic_json(Path("artifacts/next/06-inputs.json"), result)
