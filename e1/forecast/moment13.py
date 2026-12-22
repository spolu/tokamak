"""E4-B. Predict and feed back all 13 moments/fields. Compare on the original nine."""

import gc
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import numpy as np
import torch
from torch import nn

from . import big, data, fit, panels, stats, training
from .exports import cohort
from .matched import capacity_check
from .metrics import score_run
from .model import patchify, unpatchify

M3 = tuple(f"{s}_M3{d}" for s in ("elc", "ion") for d in ("par", "perp"))
FIELDS = (*data.FIELDS, *M3)
COMMON = len(data.FIELDS)
UNITS = "10^30 s^-3"
PARAMETERS = 28_084_552
NAME = "faft-zero-xl-400k-moment13"
PLAN = big.schedule(targets=big.DOUBLE_TARGETS)


def columns(index):
    if any(field in M3 for field, _ in index["missing"]):
        raise ValueError("Missing M3 frames")
    labels = index["fields_component_units"]
    indexes = []
    for key in M3:
        found = [i for i, row in enumerate(labels) if row[0] == key]
        if len(found) != 1 or tuple(labels[found[0]]) != (key, 0, UNITS):
            raise ValueError("Missing, ambiguous or mislabeled channel: " + key)
        indexes.append(found[0])
    return indexes


def load(root, case):
    # The standard loader verifies both payloads, clocks, revisions, geometry and controls.
    run = data.load(root, case)
    path = root / case.prefix / "extended"
    positions = columns(json.loads((path / "index.json").read_bytes()))
    src = np.load(path / "fields.npy", mmap_mode="r", allow_pickle=False)
    fields = np.empty((len(run.frame), len(FIELDS), *data.GRID), dtype=np.float32)
    for i in range(0, len(fields), 16):
        sl = slice(i, i + 16)
        fields[sl, :COMMON] = run.fields[sl]
        fields[sl, COMMON:] = src[sl][:, positions]
        if not np.isfinite(fields[sl, COMMON:]).all():
            raise ValueError("Nonfinite M3")
    return replace(run, fields=fields)


def common(run):
    return replace(run, fields=run.fields[:, :COMMON])


def extend(scales, runs):
    stats.require_scales(runs, "train32", scales)
    if any(r.fields.shape[1] != len(FIELDS) for r in runs):
        raise ValueError("Expected moment13 fields")
    # M3 is stored in units of 10^30 s^-3. Preserve that scale, including at replay.
    extra = stats.population(
        r.fields[i : i + 16, COMMON:].swapaxes(0, 1)
        for r in runs
        for i in range(0, len(r.frame), 16)
    )
    transform = stats.Transform(
        *(
            np.concatenate((getattr(scales.fields, key), getattr(extra, key)))
            for key in ("mean", "std", "constant")
        )
    )
    return replace(scales, fields=transform)


class Moment13(nn.Module):
    """Widen only the two patch projections of a fresh, seed-matched moment9 model."""

    def __init__(self, base):
        super().__init__()
        self.history, self.grid = base.history, base.grid
        self.variant = base.variant
        width = base.encoder.out_features
        self.encoder = nn.Linear(8 * len(FIELDS), width)
        self.condition = base.condition
        self.position = base.position
        self.blocks = base.blocks
        self.norm = base.norm
        self.decoder = nn.Linear(width, 8 * len(FIELDS))
        shared = 8 * COMMON
        with torch.no_grad():
            self.encoder.weight[:, :shared].copy_(base.encoder.weight)
            self.encoder.weight[:, shared:].zero_()
            self.encoder.bias.copy_(base.encoder.bias)
            self.decoder.weight[:shared].copy_(base.decoder.weight)
            self.decoder.bias[:shared].copy_(base.decoder.bias)

    def forward(self, history, geometry, controls):
        n = len(history)
        if (
            history.shape != (n, self.history, len(FIELDS), *self.grid)
            or geometry.shape != (n, sum(data.STATIC.values()), *self.grid)
            or controls.shape != (n, len(data.CONTROLS))
        ):
            raise ValueError("Wrong moment13 input shape")
        x = self.encoder(patchify(history))
        geo = patchify(geometry)
        ctrl = controls[:, None, None, None, :].expand(*geo.shape[:-1], -1)
        static = self.condition(torch.cat((geo, ctrl), dim=-1))
        px, py, pz = self.position
        pos = px[:, None, None, :] + py[None, :, None, :] + pz[None, None, :, :]
        x = x + (static + pos.to(static.dtype))[:, None]
        for block in self.blocks:
            x = block(x)
        return unpatchify(self.decoder(self.norm(x[:, -1])))


def build(size="xl", *, history=4):
    if size != "xl" or history != 4:
        raise ValueError("E4-B is a single four-frame XL comparison")
    model = Moment13(big.build(size, history=history))
    if sum(p.numel() for p in model.parameters()) != PARAMETERS:
        raise ValueError("Unexpected E4-B parameter count")
    return model


def contract(model, scales, *, revision, settings):
    if len(scales.fields.std) != len(FIELDS) or model.encoder.in_features != 8 * len(FIELDS):
        raise ValueError("Wrong moment13 contract")
    identity = training.contract(model, scales, revision=revision, settings=settings)
    return identity | {
        "schema": 2,
        "field_order": FIELDS,
        "m3_units": UNITS,
        "objective": "mean standardized MSE over all 13 fields",
        "selection_fields": data.FIELDS,
        "initialization": "scratch; common seed-17 projections; zero extra input columns",
    }


def extra_scores(run, transform, offsets, predictions=None):
    """Four separate M3 MSEs, with original float32 targets transformed in float64."""
    mu = transform.mean[COMMON:, None, None, None]
    std = transform.std[COMMON:, None, None, None]
    total = np.zeros(len(M3))
    for i in range(0, len(offsets), 16):
        t = offsets[i : i + 16]
        truth = (run.fields[t + 1, COMMON:] - mu) / std
        if predictions is None:
            pred = (run.fields[t, COMMON:] - mu) / std
        else:
            pred = predictions[i : i + len(t), COMMON:]
        total += np.square(pred - truth).mean(axis=(2, 3, 4)).sum(axis=0)
    if not len(offsets) or not np.isfinite(total).all():
        raise ValueError("Invalid M3 scores")
    return total / len(offsets)


def add_extra(report, scores):
    values = np.stack(scores)
    report["m3"] = {
        "mse": float(values.mean()),
        "fields": dict(zip(M3, values.mean(axis=0).tolist(), strict=True)),
        "by_run": values.tolist(),
    }
    report["mse13"] = (COMMON * report["mse"] + len(M3) * report["m3"]["mse"]) / len(FIELDS)
    return report


def leads(values, count):
    if values.ndim != 3 or values.shape[2] != len(FIELDS) or not np.isfinite(values).all():
        raise ValueError("Invalid 13-field rollout")

    def report(x):
        return {"mse": float(x.mean()), "lead_mse": x.mean((0, 2)).tolist(), "by_run": x.tolist()}

    return {
        "origins": count,
        **report(values[:, :, :COMMON]),
        "m3": report(values[:, :, COMMON:]),
        "mse13": float(values.mean()),
    }


class Panel(panels.Panel):
    """Same sampler and support as E2. Report comparable nine-field validation loss."""

    def __init__(self, runs, name, scales, device, *, nine, monitor=panels.MONITOR):
        super().__init__(
            runs,
            name,
            scales,
            device,
            history=4,
            support_history=32,
            sample_group=4,
            monitor=monitor,
        )
        self.nine = nine

    def reset(self, run, predictions=None):
        offsets = data.origins(run.frame, history=self.support_history)
        values = None if predictions is None else predictions[:, :COMMON]
        primary = score_run(
            common(run), self.nine, predictions=values, history=self.support_history
        )
        return primary, extra_scores(run, self.scales.fields, offsets, predictions)

    def summary(self, results, *, persistence=False):
        main, extra = zip(*results, strict=True)
        return add_extra(panels.report(self.runs, main, persistence=persistence), extra)

    @torch.inference_mode()
    def measure(self, model, *, full, batch=8, bf16=True):
        model.eval()
        totals, jobs = [], []
        with (
            ThreadPoolExecutor(max_workers=2) as pool,
            torch.autocast(self.frames.device.type, dtype=torch.bfloat16, enabled=bf16),
        ):
            for i, row in enumerate(self.eligible if full else self.probes):
                t = torch.as_tensor(row, device=self.device)
                pred = torch.cat(
                    [model(*self.inputs(torch.full_like(j, i), j)).float() for j in t.split(batch)]
                )
                if pred.shape != (len(t), *self.frames.shape[1:]):
                    raise ValueError("Prediction shape changed")
                if full:
                    if len(jobs) >= 2:
                        jobs[-2].result()
                    jobs.append(pool.submit(self.reset, self.runs[i], pred.cpu().numpy()))
                else:
                    totals.append(
                        (pred[:, :COMMON].double() - self.frames[t + 1, :COMMON]).square().mean()
                    )
            if full:
                return self.summary([job.result() for job in jobs])
        value = torch.stack(totals).mean().item()
        if not np.isfinite(value):
            raise FloatingPointError("Nonfinite monitor")
        return value

    @torch.inference_mode()
    def four_scores(self, model, *, full, batch=8, bf16=True):
        model.eval()
        values, count = [], 0
        with torch.autocast(self.frames.device.type, dtype=torch.bfloat16, enabled=bf16):
            for i, row in enumerate(self.support(4)):
                if not full:
                    if len(row) < self.monitor:
                        raise ValueError("Insufficient rollout support")
                    row = row[(2 * np.arange(self.monitor) + 1) * len(row) // (2 * self.monitor)]
                count += len(row)
                total = torch.zeros((4, len(FIELDS)), device=self.device, dtype=torch.float64)
                for t in torch.as_tensor(row, device=self.device).split(batch):
                    history, geo, controls = self.inputs(torch.full_like(t, i), t)
                    for lead in range(4):
                        pred = model(history, geo, controls).float()
                        diff = pred.double() - self.frames[t + lead + 1]
                        total[lead] += diff.square().mean((2, 3, 4)).sum(0)
                        if lead < 3:
                            history = torch.cat((history[:, 1:], pred[:, None]), dim=1)
                values.append(total / len(row))
        return leads(torch.stack(values).cpu().numpy(), count)


def prepare(root, device, guard):
    def read(name):
        runs = []
        for case in cohort(name):
            guard()
            runs.append(load(root, case))
        return runs

    training = read("train32")
    nine = panels.frozen([common(r) for r in training])
    scales = extend(nine, training)
    print("train32 scales verified, M3 std", scales.fields.std[COMMON:].tolist(), flush=True)
    validation = read("validation")
    base = {"native_8": {}}
    result = []
    for name, runs in (("train32", training), ("validation", validation)):
        guard()
        base["native_8"][name] = panels.baseline(root, [common(r) for r in runs], name, nine)
        p = Panel(runs, name, scales, device, nine=nine)
        base[name] = p.summary([p.reset(r) for r in runs], persistence=True)
        print(
            name,
            "moment9 and M3 persistence",
            base[name]["mse"],
            base[name]["m3"]["mse"],
            flush=True,
        )
        result.append(p)
    for horizon, expected in big.REFERENCE.counts.items():
        if tuple(sum(map(len, p.support(horizon))) for p in result) != expected:
            raise ValueError("Changed matched support")
    return *result, base


def artifacts(plan=PLAN, *, through=None):
    yield from fit.artifacts(plan, through=through)
    yield from (f"replay/{c.sid}.npz" for c in cohort("validation"))


def launch(root, dest, revision, publish, guard):
    from freerun import inputs, runner

    if (
        torch.cuda.device_count() != 1
        or "H100" not in torch.cuda.get_device_name()
        or not torch.cuda.is_bf16_supported()
    ):
        raise RuntimeError("Need one BF16 H100")
    guard()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    print(NAME, PLAN, torch.cuda.get_device_name(), torch.__version__, flush=True)
    training_panel, valid, base = prepare(root, "cuda", guard)
    guard()
    base["capacity"] = capacity_check(training_panel, PLAN, guard, factory=build)
    print("capacity verified", base["capacity"], flush=True)
    gc.collect()
    torch.cuda.empty_cache()
    torch.manual_seed(PLAN.seed)
    model = build().cuda()
    result = fit.train(
        model,
        training_panel,
        valid,
        base,
        dest,
        revision,
        publish,
        guard,
        plan=PLAN,
        track_four=True,
        early_stop=big.STOP,
        identity_factory=contract,
    )
    if result["updates"] != PLAN.updates:
        raise ValueError("No matched 400k endpoint")
    # The comparison is between budget endpoints, even if an earlier checkpoint wins reset.
    checkpoint = dest / f"recover/{PLAN.updates:05d}.pt"
    model.endpoint = NAME, fit.digest(checkpoint)
    model.eval()
    panel = inputs.Panel(valid.scales, tuple(r.marker_sha256 for r in valid.runs), {})
    for run in valid.runs:
        guard()
        record = runner.replay(model, panel, run, guard)
        path = dest / "replay" / (run.case.sid + ".npz")
        runner.save(path, record)
        publish(path)
    return result
