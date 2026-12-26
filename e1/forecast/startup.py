"""Dataset preparation for new four-frame forecasts. Startup expands training, not scoring."""

import hashlib
import json

import numpy as np
import torch

from . import panels, relative, training
from .metrics import score_run

DEFAULT_OBJECTIVE = relative.NAME
_UPDATES = {relative.NAME: relative.update, "mse": training.update}
HISTORY = 4
SUPPORT = 32
BATCH = 4


def policy(targets, *, mix=False):
    return {
        "training_targets": targets,
        "first_target": 1,
        "last_target": "last_native_frame",
        "padding": "zero_after_standardization",
        "sampling": (
            "uniform_run_then_uniform_target"
            if not mix
            else "uniform_run_then_85pct_all_10pct_first100_5pct_first20"
        ),
        "evaluation_support_history": SUPPORT,
    }


def lengths(frames):
    """Only pad before frame zero. Never hide a gap or move an origin."""
    sizes = []
    for frame in frames:
        ids = np.asarray(frame)
        if (
            ids.ndim != 1
            or ids.dtype.kind not in "iu"
            or len(ids) <= HISTORY
            or not np.array_equal(ids, np.arange(len(ids)))
        ):
            raise ValueError("Missing startup or discontinuous run")
        sizes.append(len(ids))
    return sizes


def draw(rng, sizes):
    """A fixed physical batch, run first and then one local target index per draw."""
    ids = rng.integers(len(sizes), size=BATCH)
    targets = [int(rng.integers(1, sizes[i])) for i in ids]
    return ids.tolist(), targets


def streams(plan):
    """Keep the original B8 draws, including run IDs, independent of the mixture."""
    base = np.random.default_rng(plan.seed)
    extra = np.random.default_rng([plan.seed, 1]) if getattr(plan, "startup_mix", False) else None
    return base, extra


def sampler_state(rng, extra):
    state = rng.bit_generator.state
    if extra is None:
        return state
    return {"base": state, "mixture": extra.bit_generator.state}


def restore_sampler(rng, extra, state):
    if extra is None:
        rng.bit_generator.state = state
    else:
        rng.bit_generator.state = state["base"]
        extra.bit_generator.state = state["mixture"]


def draw_batch(rng, sizes, batch, *, extra=None):
    """Keep the original ordered stream. B8 concatenates two draws before one update."""
    if extra is not None and batch != 8:
        raise ValueError("Startup mixture requires global B8")
    if batch not in (4, 8):
        raise ValueError("Expected physical batch four or eight")
    ids, targets = draw(rng, sizes)
    if batch == 8:
        more_ids, more_targets = draw(rng, sizes)
        ids.extend(more_ids)
        targets.extend(more_targets)
    if extra is not None:
        # 1700 untouched tickets, two tickets per early target, five more per first-20 target.
        for j, ticket in enumerate(extra.integers(2000, size=batch).tolist()):
            if sizes[ids[j]] <= 100:
                raise ValueError("Short run for startup mixture")
            if ticket >= 1900:
                targets[j] = 1 + ticket % 20
            elif ticket >= 1700:
                targets[j] = 1 + ticket % 100
    return ids, targets


def census(sizes, plan):
    """Replay the sampler alone; no model, validation observations or optimizer state."""
    if plan.batch != BATCH or plan.horizon != 1:
        raise ValueError("Startup training requires B=4 and H=1")
    rng = np.random.default_rng(plan.seed if plan.sample_seed is None else plan.sample_seed)
    seen = [np.zeros(n, dtype=np.int64) for n in sizes]
    stream = hashlib.sha256()
    states = {}
    for step in range(1, plan.updates + 1):
        ids, targets = draw(rng, sizes)
        stream.update(np.array([ids, targets], dtype="<i8").tobytes())
        for i, t in zip(ids, targets, strict=True):
            seen[i][t] += 1
        if step in plan.select_at:
            raw = json.dumps(rng.bit_generator.state, sort_keys=True).encode()
            states[str(step)] = hashlib.sha256(raw).hexdigest()
    padded = np.stack([s[1:HISTORY] for s in seen])
    return {
        "draw_sha256": stream.hexdigest(),
        "sampler": states,
        "unique": int(sum(np.count_nonzero(s) for s in seen)),
        "padded_unique": int(np.count_nonzero(padded)),
        "padded_by_target": padded.sum(axis=0).tolist(),
        "targets_4_to_31": int(sum(s[4:32].sum() for s in seen)),
        "targets_32_onward": int(sum(s[32:].sum() for s in seen)),
    }


class StartupTraining:
    """New fits use relative L2; all scores still come from the original MSE panel."""

    def __init__(self, base, *, objective=DEFAULT_OBJECTIVE):
        if objective not in _UPDATES:
            raise ValueError("Unknown startup objective")
        self.objective = objective
        if (
            base.name != base.scales.panel
            or not base.runs
            or any(r.case.role != "fit" for r in base.runs)
            or (base.history, base.support_history, base.sample_group) != (HISTORY, SUPPORT, BATCH)
        ):
            raise ValueError("Expected a four-frame training panel with matched score support")
        self.base = base
        self.sizes = lengths(r.frame for r in base.runs)
        self.policy = policy(sum(self.sizes) - len(self.sizes))
        self.start = torch.as_tensor(np.cumsum([0, *self.sizes[:-1]]), device=base.device)
        self.lags = torch.arange(-HISTORY, 0, device=base.device)
        self.name, self.scales = base.name, base.scales
        self.history, self.support_history = base.history, base.support_history
        self.sample_group, self.probes = base.sample_group, base.probes
        self.support, self.measure = base.support, base.measure
        self.four_scores, self.free_scores = base.four_scores, base.free_scores

    def batch(self, ids, targets):
        if (
            len(ids) != len(targets)
            or not ids
            or any(
                not isinstance(i, (int, np.integer))
                or not isinstance(t, (int, np.integer))
                or not 0 <= i < len(self.sizes)
                or not 1 <= t < self.sizes[i]
                for i, t in zip(ids, targets, strict=True)
            )
        ):
            raise ValueError("Invalid run or target")
        ids, targets = torch.as_tensor([ids, targets], device=self.base.device, dtype=torch.long)
        start = self.start[ids, None]
        local = targets[:, None] + self.lags
        # Clamp before adding the start, so padding cannot even read a preceding run.
        history = self.base.frames[start + local.clamp_min(0)]
        history.masked_fill_((local < 0)[..., None, None, None, None], 0.0)
        y = self.base.frames[start + targets[:, None]]
        return history, self.base.geo[ids], self.base.controls[ids], y

    def sample(self, rng, size, *, horizon=1):
        if size != BATCH or horizon != 1:
            raise ValueError("Startup training requires B=4 and H=1")
        return self.batch(*draw(rng, self.sizes))


def optimizer_step(panel):
    """Capacity probes and fits must exercise the same loss. Preserve legacy panels."""
    return _UPDATES[panel.objective] if isinstance(panel, StartupTraining) else training.update


def prepare(root, device, guard, *, objective=DEFAULT_OBJECTIVE):
    """Use the verified train32 loader. Only the optimizer sees the additional targets."""
    guard()
    train, valid, native = panels.prepare(
        root, device, history=HISTORY, support_history=SUPPORT, sample_group=BATCH
    )
    training = StartupTraining(train, objective=objective)
    lengths(r.frame for r in valid.runs)
    baseline = {"native_8": native}
    for panel in (train, valid):
        scores = []
        for run in panel.runs:
            guard()
            scores.append(score_run(run, panel.scales, history=SUPPORT))
        baseline[panel.name] = panels.report(panel.runs, scores, persistence=True)
    return training, valid, baseline
