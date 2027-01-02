"""Disposable E5 throughput and DDP correctness probe. Train32 only, no production launch."""

import hashlib
import json
import os
import time
from datetime import timedelta

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from . import data, e5, panels, startup
from .exports import cohort, digest
from .model import rollout_loss
from .training import update

WARMUP = 8
ISOLATED = 32
CONCURRENT = 100


def require(ok, message):
    if not ok:
        raise ValueError(message)


def pack(root, dest, guard):
    """Store standardized real frames once in a shared host cache, never padded windows."""
    torch.set_num_threads(4)
    runs = []
    for case in cohort("train32"):
        guard()
        runs.append(data.load(root, case))
    sizes = startup.lengths(r.frame for r in runs)
    require(sum(sizes) == 27126, "Wrong benchmark frame count")
    scales = panels.frozen(runs)
    dest.mkdir(mode=0o700)
    frames = np.lib.format.open_memmap(
        dest / "frames.npy", mode="w+", dtype="<f4", shape=(sum(sizes), 9, *data.GRID)
    )
    pos = 0
    for run in runs:
        guard()
        for j in range(0, len(run.frame), 16):
            block = scales.fields.apply(run.fields[j : j + 16], 1)
            frames[pos : pos + len(block)] = block
            pos += len(block)
    frames.flush()
    require(pos == len(frames), "Incomplete pack")
    np.savez(
        dest / "static.npz",
        sizes=sizes,
        geo=np.stack([scales.geometry.apply(r.geometry, 0) for r in runs]),
        ctrl=np.stack([scales.controls.apply(r.controls, 0) for r in runs]),
    )


def partition(batch, world, rank, batch_size=4):
    """Contiguous physical slices. Eight ranks require B8."""
    require(world in (1, 2, 4, 8) and world <= batch_size and 0 <= rank < world, "Rank scope")
    require(
        batch_size in (4, 8) and len(batch) == 2 and all(len(a) == batch_size for a in batch),
        "Wrong global batch",
    )
    local = batch_size // world
    sl = slice(rank * local, (rank + 1) * local)
    return batch[0][sl], batch[1][sl]


def offsets(sizes, ids, targets, horizon, *, history=4):
    require(history in (4, 8), "Context length")
    ids, targets = np.asarray(ids), np.asarray(targets)
    sizes = np.asarray(sizes)
    require(horizon in (1, 4) and ids.shape == targets.shape and ids.ndim == 1, "Window")
    require(ids.dtype.kind in "iu" and targets.dtype.kind in "iu", "Integer indices required")
    require(np.all((ids >= 0) & (ids < len(sizes))), "Run")
    require(np.all((targets >= 1) & (targets + horizon <= sizes[ids])), "Target")
    local = targets[:, None] + np.arange(-history, horizon)
    starts = np.cumsum([0, *sizes[:-1]])
    return starts[ids, None] + local.clip(min=0), local[:, :history] < 0


class Host:
    history = 4

    def __init__(self, path, device, *, history=4):
        self.history = history
        self.device = device
        with np.load(path / "static.npz", allow_pickle=False) as g:
            self.sizes = g["sizes"].tolist()
            self.geo = torch.from_numpy(g["geo"]).to(device)
            self.ctrl = torch.from_numpy(g["ctrl"]).to(device)
        # Private mapping of shared clean pages; the read-only mount prevents source mutation.
        self.frames = torch.from_numpy(
            np.load(path / "frames.npy", mmap_mode="c", allow_pickle=False)
        )
        require(self.frames.shape == (sum(self.sizes), 9, *data.GRID), "Cache shape")
        self.buffers = {}

    def batch(self, ids, t, horizon=1):
        positions, pad = offsets(self.sizes, ids, t, horizon, history=self.history)
        n = positions.size
        if n not in self.buffers:
            self.buffers[n] = torch.empty((n, 9, *data.GRID), pin_memory=True)
        buf = self.buffers[n]
        torch.index_select(self.frames, 0, torch.from_numpy(positions.ravel()), out=buf)
        # Blocking copy: the next sample can reuse this buffer without racing the DMA.
        x = buf.to(self.device).view(len(ids), self.history + horizon, 9, *data.GRID)
        hist = x[:, : self.history].contiguous()
        if pad.any():
            hist.masked_fill_(torch.from_numpy(pad).to(self.device)[..., None, None, None, None], 0)
        i = torch.as_tensor(ids, device=self.device)
        return hist, self.geo[i], self.ctrl[i], x[:, self.history :]


def check_startup(host, rank, world, guard):
    """Check all initial histories for each training run against its real frames."""
    starts = np.cumsum([0, *host.sizes[:-1]])
    for i in range(rank, len(starts), world):
        guard()
        real = host.frames[starts[i] : starts[i] + host.history + 1].to(host.device)
        for t in range(1, host.history + 1):
            h, g, c, y = host.batch([i], [t])
            expected = torch.zeros_like(h[0])
            expected[-t:] = real[:t]
            require(
                torch.equal(h[0], expected) and torch.equal(y[0, 0], real[t]), "Startup history"
            )
            require(
                torch.equal(g[0], host.geo[i]) and torch.equal(c[0], host.ctrl[i]),
                "Startup conditioning",
            )


def aligned_clock():
    torch.cuda.synchronize()
    dist.barrier()
    torch.cuda.synchronize()
    return time.perf_counter()


def slowest(start, device):
    torch.cuda.synchronize()
    t = torch.tensor(time.perf_counter() - start, device=device, dtype=torch.float64)
    dist.all_reduce(t, op=dist.ReduceOp.MAX)
    return t.item()


def gradient(model, batch, bf16):
    model.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
        loss = rollout_loss(model, *batch)
    loss.backward()
    return loss.detach().float(), torch.cat([p.grad.flatten() for p in model.parameters()])


def reference_pair(model, host, draw, rank, world):
    """Average all eight FP32 examples with strided slices. Rotate singleton ranks."""
    require(
        world in (2, 4, 8) and 0 <= rank < world and len(draw[0]) == len(draw[1]) == 8,
        "FP32 reference",
    )
    start = (rank + 1) % world if world == 8 else rank
    ids, targets = (v[start::world] for v in draw)
    ref, grad = gradient(model, host.batch(ids, targets), False)
    model.zero_grad(set_to_none=True)
    dist.reduce(ref, dst=0)
    dist.reduce(grad, dst=0)
    if rank == 0:
        return ref.div_(world), grad.div_(world)
    return None, None


def parity(model, host, rank, world, device, batch_size=4):
    # Include every padded context and at least one full history.
    draw = ([0, 7, 17, 31], [1, 2, 3, 92])
    if batch_size == 8:
        draw[0].extend([1, 8, 18, 30])
        draw[1].extend([4, 32, 63, 91])
    if getattr(host, "history", 4) == 8:
        require(batch_size == 8, "C8 preflight layout")
        draw = (draw[0], list(range(1, 8)) + [92])
    if getattr(e5, "DETERMINISTIC", False):
        ref, grad = reference_pair(model, host, draw, rank, world)
    elif rank == 0:
        ref, grad = gradient(model, host.batch(*draw), False)
        model.zero_grad(set_to_none=True)
    ddp = DistributedDataParallel(
        model, device_ids=[device.index], broadcast_buffers=False, gradient_as_bucket_view=True
    )
    loss, flat = gradient(ddp, host.batch(*partition(draw, world, rank, batch_size)), True)
    dist.all_reduce(loss)
    loss /= world
    stats = torch.zeros(4, dtype=torch.float64, device=device)
    if rank == 0:
        stats[0] = ref
        stats[1] = loss
        stats[2] = (loss - ref).abs() / ref.abs().clamp_min(1e-20)
        stats[3] = torch.nn.functional.cosine_similarity(grad, flat, dim=0)
    dist.broadcast(stats, 0)
    a, b, delta, cosine = stats.tolist()
    require(np.isfinite([a, b, delta, cosine]).all(), "Nonfinite parity check")
    require(delta <= 0.02 and cosine >= 0.98, f"Parity failed: {delta} {cosine}")
    ddp.zero_grad(set_to_none=True)
    return ddp, {"fp32": a, "bf16": b, "relative": delta, "cosine": cosine}


@torch.inference_mode()
def score(model, host, rank, world, guard):
    """Time reset and four free steps on fixed train-only windows. No selection."""
    model.eval()
    total = torch.zeros((), device=host.device, dtype=torch.float64)
    count = 0
    begin = aligned_clock()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for i in range(rank, len(host.sizes), world):
            guard()
            for h in (1, 4):
                available = host.sizes[i] - 32 - h + 1
                t = 32 + ((2 * np.arange(16) + 1) * available) // 32
                for ids in np.split(t, 4 if getattr(model, "patch", None) == (1, 1, 1) else 2):
                    hist, geo, ctrl, truth = host.batch([i] * len(ids), ids, h)
                    for j in range(h):
                        pred = model(hist, geo, ctrl).float()
                        total += (pred.double() - truth[:, j]).square().mean()
                        count += len(ids)
                        if j + 1 < h:
                            hist = torch.cat((hist[:, 1:], pred[:, None]), dim=1)
    dist.all_reduce(total)
    elapsed = slowest(begin, host.device)
    # 220 runs over eight ranks is uneven (28/27); count actual forwards.
    require(count == len(range(rank, len(host.sizes), world)) * 16 * 5, "Bad local forward count")
    frames = torch.tensor(count, device=host.device, dtype=torch.int64)
    dist.all_reduce(frames)
    require(
        len(host.sizes) in (32, 220)
        and torch.isfinite(total).item()
        and frames.item() == len(host.sizes) * 16 * 5,
        "Bad forward benchmark",
    )
    return frames.item() / elapsed


def draw_hash(draws, device, world, batch_size):
    local = torch.tensor(draws, device=device, dtype=torch.long)
    parts = [torch.empty_like(local) for _ in range(world)]
    dist.all_gather(parts, local)
    ordered = torch.cat(parts, dim=-1).cpu().numpy().astype("<i8")
    require(ordered.shape == (len(draws), 2, batch_size), "Global draw shape")
    return hashlib.sha256(ordered.tobytes()).hexdigest()


def matches_device(run_id, name, world, capability):
    """D uses a dedicated RTX Blackwell pair. Preserve the H100 requirement elsewhere."""
    if run_id == "weighted":
        return (
            world == 2
            and capability == (12, 0)
            and all(part in name for part in ("RTX", "6000", "Blackwell"))
        )
    return "H100" in name


def run(cache, out, run_id, *, concurrent, guard, wait, publish):
    """Called by one bounded torchrun group; only the leader writes files or publishes."""
    guard()
    trace_resume = getattr(e5, "DETERMINISTIC", False)
    if trace_resume:
        from . import e5_repeat

        e5_repeat.configure()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    rank, world = int(os.environ["LOCAL_RANK"]), int(os.environ["WORLD_SIZE"])
    require(world in (1, 2, 4, 8) and world == torch.cuda.device_count(), "GPU count")
    require(0 <= rank < world and int(os.environ["RANK"]) == rank, "Expected one node")
    size, _ = e5.RUNS[run_id]
    if concurrent:
        require(len(e5.DEVICES[run_id]) == world, "Assignment mismatch")
    plan = e5.schedule(run_id)
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    require(
        matches_device(
            run_id,
            torch.cuda.get_device_name(device),
            world,
            torch.cuda.get_device_capability(device),
        )
        and torch.cuda.is_bf16_supported(),
        "Device",
    )
    dist.init_process_group("nccl", timeout=timedelta(seconds=240), device_id=device)
    host = Host(cache, device, history=getattr(plan, "history", 4))
    check_startup(host, rank, world, guard)
    torch.manual_seed(plan.seed)
    model = e5.build(size).to(device)
    require(sum(p.numel() for p in model.parameters()) == e5.PARAMETERS[size], "Size")
    if rank == 0:
        initial = hashlib.sha256()
        for p in model.parameters():
            initial.update(p.detach().cpu().numpy().tobytes())
    ddp, check = parity(model, host, rank, world, device, plan.batch)
    opt = torch.optim.AdamW(ddp.parameters(), lr=plan.peak_lr, weight_decay=plan.decay)
    scheduler = torch.optim.lr_scheduler.LambdaLR(opt, plan.multiplier)
    rng, extra = startup.streams(plan)
    draws = []

    def step():
        guard()
        batch = startup.draw_batch(rng, host.sizes, plan.batch, extra=extra)
        part = partition(batch, world, rank, plan.batch)
        draws.append(part)
        lr = opt.param_groups[0]["lr"]
        loss, norm = update(ddp, opt, host.batch(*part), bf16=True)
        scheduler.step()
        value = torch.tensor(loss, device=device, dtype=torch.float64)
        dist.all_reduce(value)
        return part, lr, value.item() / world, norm

    for _ in range(WARMUP):
        step()
    dist.barrier()
    if concurrent and rank == 0:
        wait("train")
    torch.cuda.reset_peak_memory_stats(device)
    begin = aligned_clock()
    started = time.time()
    steps = CONCURRENT if concurrent else ISOLATED
    for _ in range(steps):
        _, _, loss, norm = step()
    elapsed = slowest(begin, device)
    fingerprint = draw_hash(draws, device, world, plan.batch)
    stats = {
        "run": run_id,
        "size": size,
        "ranks": world,
        "local_batch": plan.batch // world,
        "concurrent": concurrent and not getattr(e5, "SEQUENTIAL", False),
        "steps": steps,
        "warmup": WARMUP,
        "started": started,
        "seconds": elapsed,
        "targets_s": steps * plan.batch / elapsed,
        "draw_sha256": fingerprint,
        "parity": check,
        "final_batch_mse": loss,
        "gradient_norm": norm,
    }
    if hasattr(plan, "startup_mix"):
        stats.update(history=host.history, startup_mix=plan.startup_mix)
    if hasattr(e5, "OBJECTIVE"):
        stats["objective"] = e5.OBJECTIVE
        stats["final_batch_loss"] = stats.pop("final_batch_mse")
    if hasattr(e5, "OVERLAP_POLICY"):
        stats["overlap_policy"] = e5.OVERLAP_POLICY
    if hasattr(e5, "FGHI_POLICY"):
        stats["fghi_policy"] = e5.FGHI_POLICY
    if hasattr(e5, "KL_POLICY"):
        stats["kl_policy"] = e5.KL_POLICY
    if concurrent:
        if rank == 0:
            wait("score")
        stats["predictions_s"] = score(model, host, rank, world, guard)
        states = [None] * world
        dist.all_gather_object(states, (torch.get_rng_state(), torch.cuda.get_rng_state(device)))
        checkpoint = out / "probe.pt"
        if rank == 0:
            wait("save")
            stats["save_started"] = time.time()
            start = time.perf_counter()
            with checkpoint.open("xb") as f:
                torch.save(
                    {
                        "model": model.state_dict(),
                        "optimizer": opt.state_dict(),
                        "scheduler": scheduler.state_dict(),
                        "sampler": startup.sampler_state(rng, extra),
                        "states": states,
                        "run": run_id,
                        "world": world,
                        "step": len(draws),
                    },
                    f,
                )
                f.flush()
                os.fsync(f.fileno())
            publish(checkpoint)
            stats["save_s"] = time.perf_counter() - start
            stats["checkpoint_bytes"] = checkpoint.stat().st_size
            stats["checkpoint_sha256"] = digest(checkpoint)
        dist.barrier()
        if trace_resume:
            stats["deterministic"] = e5_repeat.policy()
            previous, original = e5_repeat.trace(step, model, opt)
        else:
            previous = step()
        params = [p.detach().clone() for p in model.parameters()]
        obj = torch.load(checkpoint, weights_only=True, map_location="cpu")
        require(
            obj["world"] == world and obj["run"] == run_id and obj["step"] == len(draws) - 1,
            "Restore identity",
        )
        model.load_state_dict(obj["model"], strict=True)
        opt.load_state_dict(obj["optimizer"])
        scheduler.load_state_dict(obj["scheduler"])
        startup.restore_sampler(rng, extra, obj["sampler"])
        cpu, gpu = obj["states"][rank]
        torch.set_rng_state(cpu)
        torch.cuda.set_rng_state(gpu, device)
        if trace_resume:
            resumed, replay = e5_repeat.trace(step, model, opt)
            stats["restart_checks"] = e5_repeat.compare(original, replay, world)
        else:
            resumed = step()
        diff = torch.stack(
            [(p.detach() - x).abs().max() for p, x in zip(model.parameters(), params, strict=True)]
        ).max()
        dist.all_reduce(diff, op=dist.ReduceOp.MAX)
        require(previous[:2] == resumed[:2], "Changed sampler or LR on resume")
        exact = torch.tensor(int(previous == resumed), device=device)
        dist.all_reduce(exact, op=dist.ReduceOp.MIN)
        stats["resume_max_abs"] = diff.item()
        stats["resume_exact"] = bool(exact.item() and diff.item() == 0)
    peak = torch.tensor(torch.cuda.max_memory_allocated(device), device=device)
    dist.all_reduce(peak, op=dist.ReduceOp.MAX)
    stats["peak_bytes"] = peak.item()
    stats["device_bytes"] = torch.cuda.get_device_properties(device).total_memory
    require(stats["peak_bytes"] < 0.9 * stats["device_bytes"], "Memory headroom")
    if rank == 0:
        stats["initial_sha256"] = initial.hexdigest()
        with (out / "metrics.json").open("x") as f:
            json.dump(stats, f, sort_keys=True, allow_nan=False)
        print(json.dumps(stats), flush=True)
    dist.barrier()
    dist.destroy_process_group()
