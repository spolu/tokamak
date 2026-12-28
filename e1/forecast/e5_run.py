"""One fixed-layout E5 process group. Only the external controller can start a job."""

import hashlib
import json
import math
import os
import time
from dataclasses import asdict
from datetime import timedelta
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from . import data, e5, e5_inputs, e5_panel, e5_probe, exports, fit, metrics, startup, training
from .e5_inputs import require
from .model import rollout_loss


def artifacts(run, end=None):
    plan = e5.schedule(run)
    end = plan.updates if end is None else end
    require(end in plan.select_at, "Invalid endpoint")
    yield from (
        "identity.json",
        "selection.json",
        "curves.csv",
        "terminal_train.json",
        "physics.json",
    )
    for step in range(plan.log_every, end + 1, plan.log_every):
        yield f"updates/{step:06}.csv"
    for step in range(0, end + 1, plan.recover_every):
        yield f"monitor/{step:06}.json"
        if step:
            yield f"recover/{step:06}.pt"
        if step in plan.select_at:
            yield f"scores/{step:06}.json"
    for case in exports.cohort("validation"):
        for name in ("warm", "cold", "metrics"):
            yield f"{name}/{case.sid}.npz"
        yield f"physics/{case.sid}.json"


def ordered(parts, cases):
    rows = [r for part in parts for r in part]
    by_id = {r["sid"]: r for r in rows}
    require(
        len(rows) == len(by_id) == len(cases) and set(by_id) == {c.sid for c in cases},
        "Incomplete or duplicate results",
    )
    return [by_id[c.sid] for c in cases]


def gather(rows, cases):
    parts = [None] * dist.get_world_size()
    dist.all_gather_object(parts, rows)
    return ordered(parts, cases)


def collect(rows, sizes, horizon, full, *, counts=None):
    values = np.asarray([r["errors"] for r in rows], dtype=np.float64)
    if counts is None:
        counts = [n - startup.SUPPORT - horizon + 1 if full else 16 for n in sizes]
    require(len(counts) == len(sizes) and min(counts) > 0, "Score support")
    require(
        [r["origins"] for r in rows] == counts
        and values.shape == (len(sizes), horizon, 9)
        and np.isfinite(values).all(),
        "Score coverage",
    )
    # Never average rank means or weight long simulations more heavily.
    return {
        "mse": float(values.mean()),
        "lead_mse": values.mean(axis=(0, 2)).tolist(),
        "origins": sum(counts),
        "by_run": rows,
    }


def native(root, case, marker):
    # Inputs were verified during pack and are mounted read-only for the entire job.
    folder = root / case.prefix
    require(exports.digest(folder / exports.MARKER) == marker, "Changed run")
    core, extra = [
        json.loads((folder / k / "index.json").read_bytes()) for k in ("core", "extended")
    ]
    frame, times, revision = data.clock(core, extra)
    fields = data.assemble(
        *(
            np.load(folder / k / "fields.npy", mmap_mode="r", allow_pickle=False)
            for k in ("core", "extended")
        ),
        core,
        extra,
    )
    return data.Run(
        case, frame, times, revision, fields, data.geometry(folder / "core/geometry.npz"), marker
    )


@torch.no_grad()
def evaluate(model, host, cases, root, scales, markers, guard, *, horizon, full):
    model.eval()
    rows = []
    rank, world = dist.get_rank(), dist.get_world_size()
    require(len(host.sizes) == len(cases) == len(markers), "Panel size")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for i in range(rank, len(cases), world):
            guard()
            n = host.sizes[i] - startup.SUPPORT - horizon + 1
            t = startup.SUPPORT + (np.arange(n) if full else (2 * np.arange(16) + 1) * n // 32)
            total = torch.zeros(horizon, 9, device=host.device, dtype=torch.float64)
            preds = []
            for j in range(0, len(t), 8):
                b = t[j : j + 8]
                hist, geo, ctrl, truth = host.batch([i] * len(b), b, horizon)
                for lead in range(horizon):
                    pred = model(hist, geo, ctrl).float()
                    if full and horizon == 1:
                        preds.append(pred)
                    else:
                        total[lead] += (
                            (pred.double() - truth[:, lead]).square().mean((2, 3, 4)).sum(0)
                        )
                    if lead + 1 < horizon:
                        hist = torch.cat((hist[:, 1:], pred[:, None]), 1)
            row = {"sid": cases[i].sid, "origins": len(t)}
            if full and horizon == 1:
                # Preserve the frozen full reset score: standardize truth in float64.
                run = native(root, cases[i], markers[i])
                s = metrics.score_run(
                    run, scales, predictions=torch.cat(preds).cpu().numpy(), history=startup.SUPPORT
                )
                require(s.targets == len(t), "Reset support")
                row.update(errors=[s.mse.tolist()], details=asdict(s))
                del run, preds
            else:
                row["errors"] = (total / len(t)).cpu().tolist()
            rows.append(row)
    return collect(gather(rows, cases), host.sizes, horizon, full)


def update(ddp, opt, batch):
    ddp.train()
    opt.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        loss = rollout_loss(ddp, *batch)
    value = loss.detach().double().clone()
    dist.all_reduce(value)
    if not torch.isfinite(value):
        raise FloatingPointError("Nonfinite collective loss")
    loss.backward()
    norm = torch.linalg.vector_norm(
        torch.stack([p.grad.norm() for p in ddp.parameters() if p.requires_grad])
    )
    require(math.isfinite(norm.item()), "Nonfinite reduced gradient")
    opt.step()
    return value.item() / dist.get_world_size(), norm.item()


def verify_draws(local, device, world, plan, rng, reference, *, extra=None):
    """Check the complete physical batch and the serial RNG before every recovery save."""
    require(
        len(local) == plan.recover_every
        and e5_probe.draw_hash(local, device, world, plan.batch) == reference["interval"]
        and hashlib.sha256(
            json.dumps(startup.sampler_state(rng, extra), sort_keys=True).encode()
        ).hexdigest()
        == reference["sampler"],
        "Sampler divergence",
    )


def checkpoint(path, state, publish):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as f:
        torch.save(state, f)
        f.flush()
        os.fsync(f.fileno())
    publish(path)
    return exports.digest(path)


def train(run, dest, revision, publish, guard, *, work=Path("."), draws_by_run=False):
    from freerun import e5_replay

    guard()
    root, cache = work / "inputs", work / "cache"
    rank, world = int(os.environ["LOCAL_RANK"]), int(os.environ["WORLD_SIZE"])
    require(
        world == len(e5.DEVICES[run]) == torch.cuda.device_count()
        and int(os.environ["RANK"]) == rank,
        "Layout",
    )
    require(os.environ["CUDA_VISIBLE_DEVICES"] == ",".join(map(str, e5.DEVICES[run])), "Wrong GPUs")
    device = torch.device("cuda", rank)
    torch.set_num_threads(2)
    torch.cuda.set_device(device)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    dist.init_process_group("nccl", timeout=timedelta(minutes=30), device_id=device)
    plan = e5.schedule(run)
    size = e5.RUNS[run][0]
    pins = json.loads((work / "pin.json").read_bytes())
    draws = json.loads((work / "draws.json").read_bytes())
    if draws_by_run:
        require(set(draws) == set(e5.RUNS), "Wrong sampler panel")
        draws = draws[run]
    require(
        set(draws)
        >= {str(i) for i in range(plan.recover_every, plan.updates + 1, plan.recover_every)},
        "Missing sampler intervals",
    )
    scales = e5_inputs.restore_scales(json.loads((cache / "scales.json").read_bytes()))
    train_cases, valid_cases = e5_panel.training(), exports.cohort("validation")
    valid_markers = tuple(pins["runs"][c.prefix]["sha256"] for c in valid_cases)
    require(
        scales.markers == tuple(pins["runs"][c.prefix]["sha256"] for c in train_cases),
        "Scale identity",
    )
    sparse = hasattr(e5, "continuation")
    frozen = e5.continuation(cache, device) if sparse else None
    train_host, valid_host = [
        e5.Host(cache / k, device, run, frozen)
        if sparse
        else e5_probe.Host(cache / k, device, history=getattr(plan, "history", 4))
        for k in ("train220", "validation")
    ]
    evaluate_panel = e5.evaluate if sparse else evaluate
    draw = e5.draw_batch if sparse else startup.draw_batch
    require(
        len(train_host.sizes) == 220
        and sum(train_host.sizes) == 181003
        and len(valid_host.sizes) == 16
        and sum(valid_host.sizes) == 12656,
        "Wrong panel",
    )
    torch.manual_seed(plan.seed)
    model = e5.build(size).to(device)
    require(model.history == train_host.history == valid_host.history, "Context mismatch")
    require(sum(p.numel() for p in model.parameters()) == e5.PARAMETERS[size], "Size")
    initial = hashlib.sha256()
    for p in model.parameters():
        initial.update(p.detach().cpu().numpy().tobytes())
    if sparse:
        common = e5.common_initial(model)
        probe = json.loads((dest.parent.parent / "preflight.json").read_bytes())["rows"][run]
        require(
            initial.hexdigest() == probe["initial_sha256"]
            and common == pins["initial"][size] == probe["common_sha256"],
            "Unexpected initial weights or side projection",
        )
    else:
        require(initial.hexdigest() == pins["initial"][size], "Unexpected initial weights")
    settings = asdict(plan) | {
        "run": run,
        "devices": e5.DEVICES[run],
        "world": world,
        "bf16": True,
        "recompute": False,
        "startup": startup.policy(
            sum(train_host.sizes) - len(train_cases), mix=getattr(plan, "startup_mix", False)
        ),
        "initial_sha256": initial.hexdigest(),
        "train_ids": tuple(c.sid for c in train_cases),
        "validation_markers": valid_markers,
        "early_stop": asdict(e5.STOP),
        "monitor_per_run": 16,
        "proofs": {
            k: exports.digest(work / k)
            for k in (
                "draws.json",
                "calibration.json",
                "cache/scales.json",
                "cache/persistence.json",
            )
        },
    }
    if hasattr(e5, "OBJECTIVE"):
        settings["objective"] = e5.OBJECTIVE
    if sparse:
        settings.update(e5.settings(cache, run), common_sha256=common)
    identity = training.contract(model, scales, revision=revision, settings=settings)
    ddp = DistributedDataParallel(
        model, device_ids=[rank], broadcast_buffers=False, gradient_as_bucket_view=True
    )
    opt = torch.optim.AdamW(ddp.parameters(), lr=plan.peak_lr, weight_decay=plan.decay)
    scheduler = torch.optim.lr_scheduler.LambdaLR(opt, plan.multiplier)
    rng, extra = startup.streams(plan)
    sl = e5.rank_slice(run, rank)
    curves = []
    elapsed = 0.0
    start = time.monotonic()

    def record(name, value):
        guard()
        if rank == 0:
            path = dest / name
            (fit.write_csv if name.endswith(".csv") else fit.write_json)(path, value)
            publish(path)

    def score(step, full, sha):
        def measure(panel, cases, markers, h=1):
            return evaluate_panel(
                model, panel, cases, root, scales, markers, guard, horizon=h, full=full
            )

        left = measure(train_host, train_cases, scales.markers) if not full else None
        right = measure(valid_host, valid_cases, valid_markers)
        four = measure(valid_host, valid_cases, valid_markers, 4)
        row = {
            "scope": "full" if full else "monitor",
            "step": step,
            "examples": step * plan.batch,
            "training_s": elapsed,
            "elapsed_s": time.monotonic() - start,
            "train_loss": None if full else left["mse"],
            "valid_loss": right["mse"],
            "valid_h4_loss": four["mse"],
            "valid_lead_4": four["lead_mse"][-1],
            "checkpoint_sha256": sha,
        }
        curves.append(row)
        label = "scores" if full else "monitor"
        record(
            f"{label}/{step:06}.json",
            {"curve": row, "train": left, "validation": right, "four": four},
        )
        if rank == 0:
            print(
                run,
                row["scope"],
                step,
                "reset",
                row["valid_loss"],
                "four",
                row["valid_h4_loss"],
                "lead4",
                row["valid_lead_4"],
                flush=True,
            )
        dist.barrier()

    record("identity.json", identity)
    score(0, False, None)
    torch.cuda.reset_peak_memory_stats(device)
    local = []
    fragment = []
    for step in range(1, plan.updates + 1):
        guard()
        if not fragment:
            begin = e5_probe.aligned_clock()
        ids, t = draw(rng, train_host.sizes, plan.batch, extra=extra)
        part = (ids[sl], t[sl])
        local.append(part)
        lr = opt.param_groups[0]["lr"]
        loss, norm = update(ddp, opt, train_host.batch(*part))
        scheduler.step()
        fragment.append(
            {
                "step": step,
                "examples": step * plan.batch,
                "loss": loss,
                "grad_norm": norm,
                "lr": lr,
            }
        )
        if step % plan.log_every:
            continue
        seconds = e5_probe.slowest(begin, device)
        elapsed += seconds
        record(f"updates/{step:06}.csv", fragment)
        if rank == 0:
            print(
                run,
                "step",
                step,
                "loss",
                np.mean([r["loss"] for r in fragment]),
                "targets/s",
                plan.batch * len(fragment) / seconds,
                flush=True,
            )
        fragment = []
        if step % plan.recover_every:
            continue
        reference = draws[str(step)]
        verify_draws(local, device, world, plan, rng, reference, extra=extra)
        local = []
        states = [None] * world
        dist.all_gather_object(states, (torch.get_rng_state(), torch.cuda.get_rng_state(device)))
        path = dest / f"recover/{step:06}.pt"
        digests = [None]
        if rank == 0:
            digests[0] = checkpoint(
                path,
                {
                    "identity": identity,
                    "step": step,
                    "model": model.state_dict(),
                    "optimizer": opt.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "sampler": startup.sampler_state(rng, extra),
                    "states": states,
                    "world": world,
                    "run": run,
                    "draw_sha256": reference["draw_sha256"],
                    "training_s": elapsed,
                },
                publish,
            )
        dist.broadcast_object_list(digests, src=0)
        sha = digests[0]
        score(step, False, sha)
        if step in plan.select_at:
            score(step, True, sha)
            stop = e5.STOP.triggered(curves)
            vote = torch.tensor(int(stop), device=device)
            dist.all_reduce(vote)
            require(vote.item() in (0, world), "Early stop disagreement")
            if stop or step == plan.updates:
                break
    terminal = evaluate_panel(
        model, train_host, train_cases, root, scales, scales.markers, guard, horizon=1, full=True
    )
    record("terminal_train.json", terminal)
    record("curves.csv", curves)
    peak = torch.tensor(torch.cuda.max_memory_allocated(device), device=device)
    dist.all_reduce(peak, op=dist.ReduceOp.MAX)
    record(
        "selection.json",
        {
            "selected": fit.select(curves),
            "terminal": curves[-1],
            "reason": "early_stop" if step < plan.updates else "budget",
            "peak_bytes": peak.item(),
            "draws": draws[str(step)],
        },
    )
    guard()
    dist.barrier()
    # Reload the actual terminal checkpoint, not a reset-selected replacement.
    require(exports.digest(path) == sha, "Terminal checkpoint changed")
    state = torch.load(path, map_location="cpu", weights_only=True)
    require(
        state["identity"] == identity
        and state["step"] == step
        and state["scheduler"]["last_epoch"] == step,
        "Terminal contract",
    )
    model.load_state_dict(state["model"], strict=True)
    del state
    model.eval()
    model.endpoint = run, sha
    reports = e5_replay.evaluate(
        model,
        root,
        dest,
        scales,
        valid_markers,
        json.loads((work / "calibration.json").read_bytes()),
        rank,
        world,
        guard,
        initializer=(lambda i, r: e5.initialize(model, valid_host, i, r)) if sparse else None,
    )
    persistence = (
        json.loads((cache / "origin.json").read_bytes())["validation"]["persistence"]
        if sparse
        else json.loads((cache / "persistence.json").read_bytes())["validation"]["mse"]
    )
    reports = gather(reports, valid_cases)
    if rank == 0:
        for case in valid_cases:
            for name in ("warm", "cold", "metrics", "physics"):
                guard()
                suffix = "json" if name == "physics" else "npz"
                publish(dest / name / (case.sid + "." + suffix))
        record(
            "physics.json",
            e5_replay.summary(
                dest,
                reports,
                curves[-1]["valid_loss"],
                persistence,
                json.loads((work / "calibration.json").read_bytes()),
            ),
        )
        require(
            {str(p.relative_to(dest)) for p in dest.rglob("*") if p.is_file()}
            == set(artifacts(run, step)),
            "Result inventory",
        )
    dist.barrier()
    dist.destroy_process_group()
