"""E1 fixed training schedules. Validation never feeds back to the optimizer."""

import csv
import json
import math
import time
from dataclasses import asdict, dataclass

import numpy as np
import torch

from .exports import digest
from .model import AxialT
from .panels import SCALE_PIN, prepare
from .startup import StartupTraining, census, optimizer_step
from .training import contract, save


@dataclass(frozen=True)
class Schedule:
    seed: int = 17
    batch: int = 4
    updates: int = 25_000
    warmup: int = 500
    peak_lr: float = 3e-4
    decay: float = 0.01
    log_every: int = 100
    recover_every: int = 500
    select_at: tuple = (1000, 5000, 10000, 15000, 20000, 25000)
    horizon: int = 1
    initialization: str = "scratch"
    parent_sha256: str | None = None
    sample_seed: int | None = None
    eight_every: int | None = None

    def multiplier(self, index):
        # LambdaLR receives zero for the first optimizer update.
        step = index + 1
        if step <= self.warmup:
            return step / self.warmup
        p = min(1.0, (step - self.warmup) / (self.updates - self.warmup))
        return 0.1 + 0.45 * (1 + math.cos(math.pi * p))


@dataclass(frozen=True)
class EarlyStop:
    """Stop only after consecutive full validation losses above the prior best."""

    patience: int
    relative_rise: float

    def __post_init__(self):
        if type(self.patience) is not int or self.patience < 1:
            raise ValueError("Expected positive patience")
        if not math.isfinite(self.relative_rise) or self.relative_rise < 0:
            raise ValueError("Invalid relative rise")

    def triggered(self, curves):
        losses = [r["valid_loss"] for r in curves if r["scope"] == "full"]
        if not all(math.isfinite(x) and x >= 0 for x in losses):
            raise FloatingPointError("Invalid validation loss")
        if len(losses) <= self.patience:
            return False
        threshold = min(losses[: -self.patience]) * (1 + self.relative_rise)
        return all(x > threshold for x in losses[-self.patience :])


def artifacts(plan, *, through=None):
    end = plan.updates if through is None else through
    if end not in plan.select_at or not 0 < end <= plan.updates:
        raise ValueError("Expected a full evaluation boundary")
    yield from ("baseline.json", "identity.json", "updates.csv", "curves.csv", "selection.json")
    for step in range(plan.log_every, end + 1, plan.log_every):
        yield f"updates/{step:05d}.csv"
    for step in range(0, end + 1, plan.recover_every):
        yield f"monitor/{step:05d}.json"
        if step:
            yield f"recover/{step:05d}.pt"
    for step in plan.select_at:
        if step <= end:
            yield f"scores/{step:05d}.json"


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as f:
        json.dump(value, f, allow_nan=False, sort_keys=True, default=lambda a: a.tolist())


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def select(curves):
    """Full-panel validation only. Never rank by minibatches or fixed monitoring windows."""
    return min(
        (r for r in curves if r["scope"] == "full"), key=lambda r: (r["valid_loss"], r["step"])
    )


def train(
    model,
    train_panel,
    valid_panel,
    baselines,
    dest,
    revision,
    publish,
    guard,
    *,
    plan=Schedule(),
    bf16=True,
    track_four=False,
    early_stop=None,
    identity_factory=contract,
):
    """publish(path) must return only after durable, independent checksum verification."""
    if plan.horizon not in (1, 4, 8) or (plan.horizon == 8 and not plan.eight_every):
        raise ValueError("Unsupported horizon or missing eight-step checks")
    if plan.eight_every is not None and (
        plan.eight_every <= 0
        or plan.eight_every % plan.recover_every
        or plan.updates % plan.eight_every
    ):
        raise ValueError("Misaligned eight-step checks")
    if train_panel.name != "train32" or valid_panel.name != "validation":
        raise ValueError("Wrong panels")
    if (
        model.history != train_panel.history
        or model.history != valid_panel.history
        or train_panel.support_history != valid_panel.support_history
    ):
        raise ValueError("Mismatched model context or evaluation support")
    if (
        plan.updates % plan.recover_every
        or plan.recover_every % plan.log_every
        or not plan.select_at
        or plan.select_at[-1] != plan.updates
        or any(i <= 0 or i % plan.recover_every for i in plan.select_at)
    ):
        raise ValueError("Inconsistent schedule")
    if dest.exists():
        raise FileExistsError("Never overwrite an existing fit")
    settings = asdict(plan) | {
        "recompute": False,
        "device": torch.cuda.get_device_name() if next(model.parameters()).is_cuda else "cpu",
        "bf16": bf16,
        "monitor_per_run": len(train_panel.probes[0]),
        "scales": SCALE_PIN,
        "validation_markers": [r.marker_sha256 for r in valid_panel.runs],
    }
    update = optimizer_step(train_panel)
    if isinstance(train_panel, StartupTraining):
        # Frozen E4b MSE checkpoints predate the objective key.
        if train_panel.objective != "mse":
            settings["objective"] = train_panel.objective
        # Replay the planned draws with a private RNG, not the optimizer's RNG.
        baselines = baselines | {"startup": census(train_panel.sizes, plan)}
        settings["startup"] = train_panel.policy
    dest.mkdir(parents=True)
    if early_stop is not None:
        settings["early_stop"] = asdict(early_stop)
    if track_four:
        settings["track_four"] = True
    if train_panel.sample_group is not None or train_panel.support_history != model.history:
        settings.update(
            support_history=train_panel.support_history, sample_group=train_panel.sample_group
        )
    identity = identity_factory(model, train_panel.scales, revision=revision, settings=settings)
    optimizer = torch.optim.AdamW(model.parameters(), lr=plan.peak_lr, weight_decay=plan.decay)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, plan.multiplier)
    rng = np.random.default_rng(plan.seed if plan.sample_seed is None else plan.sample_seed)
    curves, updates = [], []
    device = next(model.parameters()).device

    def record(name, data):
        path = dest / name
        (write_csv if name.endswith(".csv") else write_json)(path, data)
        publish(path)

    record("identity.json", identity)
    record("baseline.json", baselines)
    start = time.monotonic()
    training_s = 0.0
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    def point(step, scope, lr, checkpoint):
        guard()
        full = scope == "full"
        begin = time.monotonic()
        left = train_panel.measure(model, full=full, bf16=bf16)
        guard()
        right = valid_panel.measure(model, full=full, bf16=bf16)
        train_loss = left["mse"] if full else left
        valid_loss = right["mse"] if full else right
        rollout = {}
        extra = {}
        if track_four or plan.horizon in (4, 8):
            # Evaluation only. The sampler below still uses exactly plan.horizon targets.
            for panel, key in ((train_panel, "train"), (valid_panel, "valid")):
                if full and key == "train":
                    continue
                guard()
                report = panel.four_scores(model, full=full, bf16=bf16)
                rollout[key] = report
                extra[f"{key}_h4_loss"] = report["mse"]
                for lead, value in enumerate(report["lead_mse"], 1):
                    extra[f"{key}_lead_{lead}"] = value
        eight = {}
        if plan.eight_every and (
            (full and step == plan.updates) or (not full and step % plan.eight_every == 0)
        ):
            # H=8 has fewer valid windows. Do not mix its first four leads with H=4.
            for panel, key in ((train_panel, "train"), (valid_panel, "valid")):
                if full and key == "train":
                    continue
                guard()
                report = panel.free_scores(model, 8, full=full, bf16=bf16)
                eight[key] = report
                extra[f"{key}_h8_loss"] = report["mse"]
                for lead, value in enumerate(report["lead_mse"], 1):
                    extra[f"{key}_h8_lead_{lead}"] = value
        row = {
            "step": step,
            "examples": step * plan.batch,
            "scope": scope,
            "elapsed_s": time.monotonic() - start,
            "training_s": training_s,
            "unix_s": time.time(),
            "eval_s": time.monotonic() - begin,
            "lr": lr,
            "train_loss": train_loss,
            "valid_loss": valid_loss,
            "origins_s": step * plan.batch / training_s if training_s else 0.0,
            "peak_allocated": torch.cuda.max_memory_allocated(device)
            if device.type == "cuda"
            else 0,
        }
        row.update(extra)
        curves.append(row)
        payload = {"curve": row, "checkpoint_sha256": checkpoint}
        if rollout:
            payload["rollout"] = rollout
        if eight:
            payload["eight"] = eight
        if full:
            payload.update(train32=left, validation=right)
        record(f"{'scores' if full else 'monitor'}/{step:05d}.json", payload)
        print(json.dumps(row, allow_nan=False), flush=True)

    point(0, "monitor", 0.0, None)
    for step in range(1, plan.updates + 1):
        guard()
        lr = optimizer.param_groups[0]["lr"]
        begin = time.monotonic()
        batch = train_panel.sample(rng, plan.batch, horizon=plan.horizon)
        loss, norm = update(model, optimizer, batch, bf16=bf16, recompute=False)
        scheduler.step()
        training_s += time.monotonic() - begin
        updates.append(
            {
                "step": step,
                "examples": step * plan.batch,
                "elapsed_s": time.monotonic() - start,
                "training_s": training_s,
                "unix_s": time.time(),
                "lr": lr,
                "batch_train_loss": loss,
                "gradient_norm": norm,
            }
        )
        if step % plan.log_every == 0:
            record(f"updates/{step:05d}.csv", updates[-plan.log_every :])
        if step % plan.recover_every == 0:
            guard()
            path = dest / f"recover/{step:05d}.pt"
            h = save(
                path,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                rng=rng,
                step=step,
                identity=identity,
            )
            publish(path)
            point(step, "monitor", lr, h)
            if step in plan.select_at:
                point(step, "full", lr, h)
                if early_stop is not None and early_stop.triggered(curves):
                    break
    best = select(curves)
    key = f"recover/{best['step']:05d}.pt"
    result = {
        "selected": best,
        "checkpoint": key,
        "sha256": digest(dest / key),
        "updates": step,
        "examples": step * plan.batch,
        "elapsed_s": time.monotonic() - start,
        "training_s": training_s,
    }
    if early_stop is not None:
        result["stop_reason"] = "validation_rise" if step < plan.updates else "budget"
    record("updates.csv", updates)
    record("curves.csv", curves)
    record("selection.json", result)
    return result


def launch(root, dest, revision, publish, guard, *, gpu="h100"):
    from .probe import matches_gpu

    if (
        gpu not in ("h100", "rtx4500b")
        or torch.cuda.device_count() != 1
        or not matches_gpu(gpu, torch.cuda.get_device_name(0))
        or not torch.cuda.is_bf16_supported()
    ):
        raise RuntimeError(f"Expected exactly one BF16-capable {gpu}")
    guard()
    plan = Schedule()
    torch.set_num_threads(4)
    torch.manual_seed(plan.seed)
    torch.set_float32_matmul_precision("highest")
    print(
        "device", torch.cuda.get_device_name(0), torch.__version__, torch.version.cuda, flush=True
    )
    train_panel, valid_panel, baseline = prepare(root, "cuda")
    guard()
    print(
        "baselines verified", baseline["train32"]["mse"], baseline["validation"]["mse"], flush=True
    )
    return train(
        AxialT().cuda(),
        train_panel,
        valid_panel,
        baseline,
        dest,
        revision,
        publish,
        guard,
        plan=plan,
    )
