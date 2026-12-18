"""E1 H=1: frozen scales, device-resident frames and matched train/validation evaluation."""

import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch

from .data import FIELDS, HISTORY, load, origins
from .exports import cohort, digest
from .metrics import aggregate, evaluate, mean_only_diagnostic, score_run
from .pilot import check_references
from .stats import fit, require_scales

SCALE_FILE = Path(__file__).resolve().parents[2] / "results/E0/train32-scales.json"
SCALE_PIN = "a40014f4108ce0393fbb4f6b92867f4773c532ce19d3b9b7fb37d82c5eefbd0f"
BASELINES = {"train32": (26870, 0.16312909863732453), "validation": (12528, 0.15904346958385035)}
GROUPS = {"k1.2_absdelta0.15": (7908, 0.15906822), "k1.8_absdelta0.60": (4620, 0.15901872)}
MONITOR = 16


def frozen(runs):
    if digest(SCALE_FILE) != SCALE_PIN:
        raise ValueError("Frozen E0 scales changed")
    source = json.loads(SCALE_FILE.read_bytes())
    ref = source["moment9"]
    if (
        source["training_ids"] != [r.case.sid for r in runs]
        or tuple(ref["fields"]) != FIELDS
        or source["history_frames"] != HISTORY
        or source["eligible_origins"] != 26870
        or ref["cell_count"] != sum(r.fields.size // len(FIELDS) for r in runs)
    ):
        raise ValueError("Training support changed")
    scales = fit(runs, "train32")
    mu, std = np.array(ref["mean"]), np.array(ref["std"])
    np.testing.assert_allclose((scales.fields.mean - mu) / std, 0, atol=1e-10)
    np.testing.assert_allclose(scales.fields.std, std, rtol=1e-10, atol=0)
    return replace(scales, fields=replace(scales.fields, mean=mu, std=std))


def report(runs, scores, *, persistence=False):
    """Keep the per-run reductions for auditing; never average raw samples across runs."""

    def subset(rows):
        result = aggregate(rows)
        if persistence:
            result["last_binormal_mean_only"] = mean_only_diagnostic(rows)
        return result

    result = subset(scores)
    for attr in ("group", "power", "sign"):
        groups = {}
        for run, s in zip(runs, scores, strict=True):
            c = run.case
            key = ("+" if c.delta > 0 else "-") if attr == "sign" else str(getattr(c, attr))
            groups.setdefault(key, []).append(s)
        result[attr] = {k: subset(v) for k, v in sorted(groups.items())}
    result["by_run"] = {r.case.sid: asdict(s) for r, s in zip(runs, scores, strict=True)}
    return result


def baseline(root, runs, panel, scales):
    _, scores = evaluate(runs, panel, scales)
    worst = check_references(root, runs, scales, scores)
    result = report(runs, scores, persistence=True)
    count, mse = BASELINES[panel]
    if result["targets"] != count or abs(result["mse"] - mse) > 1e-10:
        raise ValueError("E0 persistence mismatch")
    if panel == "validation":
        for name, (n, value) in GROUPS.items():
            group = result["group"][name]
            if group["targets"] != n or round(group["mse"], 8) != value:
                raise ValueError("Validation group mismatch")
    result["max_abs_reference_error"] = worst
    return result


class Panel:
    """Prestandardize each frame once. All offsets are checked before joining run buffers."""

    def __init__(
        self,
        runs,
        panel,
        scales,
        device,
        *,
        monitor=MONITOR,
        history=HISTORY,
        support_history=None,
        sample_group=None,
    ):
        require_scales(runs, panel, scales)
        # Keep the scored origins fixed even if the model sees a shorter suffix.
        self.history = history
        self.support_history = history if support_history is None else support_history
        if (
            type(history) is not int
            or history < 1
            or type(self.support_history) is not int
            or self.support_history < history
        ):
            raise ValueError("Support must include the complete model history")
        if sample_group is not None and (type(sample_group) is not int or sample_group < 1):
            raise ValueError("Invalid sampler group")
        self.sample_group = sample_group
        self.runs, self.name, self.scales, self.device = runs, panel, scales, device
        self.frames = torch.empty(
            (sum(len(r.frame) for r in runs), *runs[0].fields.shape[1:]),
            dtype=torch.float32,
            device=device,
        )
        self.eligible = []
        self.probes = []
        self.four = []
        self.eight = []
        self.monitor = monitor
        start = 0
        for r in runs:
            targets = origins(r.frame, history=self.support_history) + start
            if len(targets) < monitor:
                raise ValueError("Not enough origins for monitor")
            self.eligible.append(targets)
            self.four.append(origins(r.frame, 4, history=self.support_history) + start)
            self.eight.append(origins(r.frame, 8, history=self.support_history) + start)
            # Fixed midpoint in each of 16 equal-count strata, including short trajectories.
            self.probes.append(
                targets[(2 * np.arange(monitor) + 1) * len(targets) // (2 * monitor)]
            )
            for j in range(0, len(r.frame), 32):
                data = scales.fields.apply(r.fields[j : j + 32], 1)
                self.frames[start + j : start + j + len(data)].copy_(torch.from_numpy(data))
            start += len(r.frame)
        self.geo = torch.as_tensor(
            np.stack([scales.geometry.apply(r.geometry, 0) for r in runs]), device=device
        )
        self.controls = torch.as_tensor(
            np.stack([scales.controls.apply(r.controls, 0) for r in runs]), device=device
        )
        self.lags = torch.arange(1 - self.history, 1, device=device)

    def inputs(self, ids, t):
        return self.frames[t[:, None] + self.lags], self.geo[ids], self.controls[ids]

    def support(self, horizon):
        if horizon not in (1, 4, 8):
            raise ValueError("Expected H=1, H=4 or H=8")
        rows = {1: self.eligible, 4: self.four, 8: self.eight}[horizon]
        if any(len(row) == 0 for row in rows):
            raise ValueError("Incomplete rollout support")
        return rows

    def sample(self, rng, size, *, horizon=1):
        if self.name != "train32":
            raise ValueError("Only train32 is available to the optimizer")
        eligible = self.support(horizon)
        # Draw groups in the same order as the batch-4 control. Larger batches
        # concatenate the draws before the forward pass, never the gradients.
        group = self.sample_group or size
        if size < 1 or size % group:
            raise ValueError("Batch must contain whole sampler groups")
        rows, offsets = [], []
        for _ in range(size // group):
            chosen = rng.integers(len(self.runs), size=group)
            rows.extend(chosen.tolist())
            offsets.extend(rng.choice(eligible[i]) for i in chosen)
        ids, t = torch.as_tensor([rows, offsets], dtype=torch.long, device=self.device)
        future = t[:, None] + torch.arange(1, horizon + 1, device=self.device)
        return (*self.inputs(ids, t), self.frames[future])

    def four_scores(self, model, *, full, batch=8, bf16=True):
        return self.free_scores(model, 4, full=full, batch=batch, bf16=bf16)

    @torch.inference_mode()
    def free_scores(self, model, horizon, *, full, batch=8, bf16=True):
        """Every lead uses the same eligible histories within this rollout horizon."""
        model.eval()
        errors = []
        counts = []
        with torch.autocast(self.frames.device.type, dtype=torch.bfloat16, enabled=bf16):
            for j, row in enumerate(self.support(horizon)):
                if not full and len(row) < self.monitor:
                    raise ValueError("Not enough rollout origins")
                if not full:
                    row = row[(2 * np.arange(self.monitor) + 1) * len(row) // (2 * self.monitor)]
                counts.append(len(row))
                total = torch.zeros((horizon, len(FIELDS)), device=self.device, dtype=torch.float64)
                for t in torch.as_tensor(row, device=self.device).split(batch):
                    hist, geo, ctrl = self.inputs(torch.full_like(t, j), t)
                    for lead in range(horizon):
                        pred = model(hist, geo, ctrl).float()
                        diff = pred.double() - self.frames[t + lead + 1]
                        total[lead] += diff.square().mean((2, 3, 4)).sum(0)
                        if lead + 1 < horizon:
                            hist = torch.cat((hist[:, 1:], pred[:, None]), dim=1)
                errors.append(total / len(row))
        values = torch.stack(errors).cpu().numpy()
        if not np.isfinite(values).all():
            raise FloatingPointError("Nonfinite rollout score")
        return {
            "origins": sum(counts),
            "mse": float(values.mean()),
            "lead_mse": values.mean((0, 2)).tolist(),
            "by_run": values.tolist(),
        }

    @torch.inference_mode()
    def measure(self, model, *, full, batch=8, bf16=True):
        """Independent reset at each origin; full scoring uses original targets in float64."""
        model.eval()
        totals = []
        rows = self.eligible if full else self.probes
        with (
            ThreadPoolExecutor(max_workers=2) as pool,
            torch.autocast(self.frames.device.type, dtype=torch.bfloat16, enabled=bf16),
        ):
            jobs = []
            for j, (r, row) in enumerate(zip(self.runs, rows, strict=True)):
                offsets = torch.as_tensor(row, device=self.device)
                preds = []
                for t in offsets.split(batch):
                    ids = torch.full_like(t, j)
                    pred = model(*self.inputs(ids, t)).float()
                    if pred.shape != (len(t), *self.frames.shape[1:]):
                        raise ValueError("Prediction shape changed")
                    preds.append(pred)
                values = torch.cat(preds)
                if full:
                    # Bound queued predictions, overlap NumPy scoring with the next GPU run.
                    if len(jobs) >= 2:
                        jobs[-2].result()
                    jobs.append(
                        pool.submit(
                            score_run,
                            r,
                            self.scales,
                            predictions=values.cpu().numpy(),
                            history=self.support_history,
                        )
                    )
                else:
                    totals.append((values.double() - self.frames[offsets + 1]).square().mean())
            if full:
                return report(self.runs, [job.result() for job in jobs])
        loss = torch.stack(totals).mean().item()
        if not np.isfinite(loss):
            raise FloatingPointError("Invalid monitor loss")
        return loss


def prepare(root, device, *, history=HISTORY, support_history=None, sample_group=None):
    train = [load(root, c) for c in cohort("train32")]
    scales = frozen(train)
    training = baseline(root, train, "train32", scales)
    valid = [load(root, c) for c in cohort("validation")]
    validation = baseline(root, valid, "validation", scales)
    return (
        Panel(
            train,
            "train32",
            scales,
            device,
            history=history,
            support_history=support_history,
            sample_group=sample_group,
        ),
        Panel(
            valid, "validation", scales, device, history=history, support_history=support_history
        ),
        {"train32": training, "validation": validation},
    )
