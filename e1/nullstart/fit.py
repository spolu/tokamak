"""E4b. Train through startup, with literal zero inputs only before physical frame 0."""

import gc
import hashlib
import json
from functools import partial

import numpy as np
import torch

from forecast import big, panels, training
from forecast.exports import cohort
from forecast.fit import train
from forecast.matched import capacity_check
from forecast.metrics import score_run

PLAN = big.schedule(targets=big.DOUBLE_TARGETS)
POLICY = {
    "experiment": "E4b",
    "training_targets": 27094,
    "first_target": 1,
    "last_target": "last_native_frame",
    "padding": "zero_after_standardization",
    "sampling": "uniform_run_then_uniform_target",
    "evaluation_support_history": 32,
}


def lengths(frames):
    """Only pad before frame zero. Never hide a gap or move an origin."""
    sizes = []
    for frame in frames:
        if len(frame) < 5 or not np.array_equal(frame, np.arange(len(frame))):
            raise ValueError("Missing startup or discontinuous run")
        sizes.append(len(frame))
    return sizes


def draw(rng, sizes):
    """A fixed physical batch, run first and then one local target index per draw."""
    ids = rng.integers(len(sizes), size=PLAN.batch)
    targets = [int(rng.integers(1, sizes[i])) for i in ids]
    return ids.tolist(), targets


def census(sizes):
    """Replay the sampler alone; no model, validation observations or optimizer state."""
    rng = np.random.default_rng(PLAN.seed)
    seen = [np.zeros(n, dtype=np.int64) for n in sizes]
    stream = hashlib.sha256()
    states = {}
    for step in range(1, PLAN.updates + 1):
        ids, targets = draw(rng, sizes)
        stream.update(np.array([ids, targets], dtype="<i8").tobytes())
        for i, t in zip(ids, targets, strict=True):
            seen[i][t] += 1
        if step in PLAN.select_at:
            raw = json.dumps(rng.bit_generator.state, sort_keys=True).encode()
            states[str(step)] = hashlib.sha256(raw).hexdigest()
    padded = np.stack([s[1:4] for s in seen])
    return {
        "draw_sha256": stream.hexdigest(),
        "sampler": states,
        "unique": int(sum(np.count_nonzero(s) for s in seen)),
        "padded_unique": int(np.count_nonzero(padded)),
        "padded_by_target": padded.sum(axis=0).tolist(),
        "targets_4_to_31": int(sum(s[4:32].sum() for s in seen)),
        "targets_32_onward": int(sum(s[32:].sum() for s in seen)),
    }


class NullTraining:
    """Expand only the optimizer support. Bind every score to the original panel."""

    def __init__(self, base):
        if (base.name, base.history, base.support_history, base.sample_group) != (
            "train32",
            4,
            32,
            4,
        ):
            raise ValueError("Expected the training side of the XL comparison")
        self.base = base
        self.sizes = lengths(r.frame for r in base.runs)
        self.start = torch.as_tensor(np.cumsum([0, *self.sizes[:-1]]), device=base.device)
        self.lags = torch.arange(-4, 0, device=base.device)
        self.name, self.scales = base.name, base.scales
        self.history, self.support_history = base.history, base.support_history
        self.sample_group, self.probes = base.sample_group, base.probes
        self.measure, self.four_scores = base.measure, base.four_scores

    def batch(self, ids, targets):
        if (
            len(ids) != len(targets)
            or not ids
            or any(
                not 0 <= i < len(self.sizes) or not 1 <= t < self.sizes[i]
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
        if size != PLAN.batch or horizon != 1:
            raise ValueError("E4b requires B=4 and H=1")
        return self.batch(*draw(rng, self.sizes))


def identity(model, scales, *, revision, settings):
    return training.contract(
        model, scales, revision=revision, settings=settings | {"startup": POLICY}
    )


def launch(root, dest, revision, publish, guard):
    if (
        torch.cuda.device_count() != 1
        or "H100" not in torch.cuda.get_device_name()
        or not torch.cuda.is_bf16_supported()
    ):
        raise RuntimeError("Need one BF16 H100")
    guard()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    control, valid, native = panels.prepare(
        root, "cuda", history=4, support_history=32, sample_group=4
    )
    for h, counts in big.REFERENCE.counts.items():
        if tuple(sum(map(len, p.support(h))) for p in (control, valid)) != counts:
            raise ValueError("Changed matched score support")
    fit = NullTraining(control)
    if (
        tuple(r.case for r in control.runs) != tuple(cohort("train32"))
        or sum(n - 1 for n in fit.sizes) != POLICY["training_targets"]
    ):
        raise ValueError("Changed training support")
    baseline = {"native_8": native, "startup": census(fit.sizes)}
    for panel in (control, valid):
        scores = []
        for run in panel.runs:
            guard()
            scores.append(score_run(run, panel.scales, history=32))
        baseline[panel.name] = panels.report(panel.runs, scores, persistence=True)
    factory = partial(big.build, "xl")
    baseline["capacity"] = capacity_check(fit, PLAN, guard, factory=factory)
    print("E4b support verified", POLICY, baseline["startup"], flush=True)
    gc.collect()
    torch.cuda.empty_cache()
    torch.manual_seed(PLAN.seed)
    return train(
        factory(history=4).cuda(),
        fit,
        valid,
        baseline,
        dest,
        revision,
        publish,
        guard,
        plan=PLAN,
        track_four=True,
        early_stop=big.STOP,
        identity_factory=identity,
    )
