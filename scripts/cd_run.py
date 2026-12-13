"""One C2/D2 worker. No allocation, cross-node writes, or test data entry point."""

import argparse
import gc
import math
import os
import time
from time import perf_counter

import cd_data
import cd_fit
import cd_plan as plan
import cd_smoke
import m_batches as b
import m_fit
import m_profile as p
import torch
from filelock import FileLock

from tokop.cli.budget import Budget, atomic_json
from tokop.data.source import digest


class Quota(Budget):
    """Enforce exact fit reservations, including prior checkpoint time, under a node deadline."""

    def __init__(self, path, deadline, limits):
        super().__init__(path)
        self.deadline, self.limits = deadline, limits
        if not self.used.keys() <= limits.keys() | {"setup"} or any(
            not math.isfinite(v) or not 0 <= v <= limits.get(k, plan.SETUP) for k, v in self.used.items()
        ):
            raise ValueError("Invalid run ledger")

    def check(self):
        now = time.monotonic()
        left = min(
            self.deadline - time.time(),
            self.limits.get(self.key, plan.SETUP) - self.used.get(self.key, 0) - (now - self.start),
        )
        if left <= 5:
            raise TimeoutError(f"Reservation exhausted: {self.key}")
        if now >= self.next_flush:
            self.flush(reserve=min(30, left))

    def select(self, key):
        if key != "setup" and key not in self.limits:
            raise ValueError("Unassigned job")
        super().select(key)


def checkpoint_io(path, name, net, opt, x, decoder, stats):
    start = perf_counter()
    p.durable(path, {"weights": net.state_dict(), "optimizer": opt.state_dict()})
    saved = perf_counter()
    row = torch.load(path, map_location="cpu", weights_only=True)
    read = perf_counter() - saved
    other, optim, _ = cd_smoke.initialize(name, 17, x.profiles.device, decoder, stats)
    other.load_state_dict(row["weights"])
    optim.load_state_dict(row["optimizer"])
    if not opt.state or not len(optim.state) == len(opt.state) == len(list(net.parameters())):
        raise ValueError("Missing optimizer state")
    with torch.no_grad():
        a, b = net.eval()(*x), other.eval()(*x)
        for actual, expected in zip((*a[:4], *a.diagnostics), (*b[:4], *b.diagnostics), strict=True):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    size = path.stat().st_size
    path.unlink()
    return {"write_s": saved - start, "read_s": read, "bytes": size, "reloaded": True}


def measure(root, node, name, micro, audit, windows, data, decoder, budget):
    torch.cuda.reset_peak_memory_stats()
    net, opt, obj = cd_smoke.initialize(name, 17, "cuda", decoder, audit["stats"])
    n = len(data["train"])
    torch.cuda.synchronize()
    start = perf_counter()
    order, panel = p.epoch_inputs(n, 17, 1, "cuda")
    torch.cuda.synchronize()
    panel_s = perf_counter() - start
    timings = []
    for i in range(p.WARMUP + p.STEPS):
        budget.check()
        batch = order[p.BATCH * i : p.BATCH * (i + 1)]
        torch.cuda.synchronize()
        start = perf_counter()
        terms, norm = p.smoke.step(net, opt, data["train"], batch, panel, obj, micro=micro, limit=budget)
        torch.cuda.synchronize()
        elapsed = perf_counter() - start
        if not torch.isfinite(terms).all() or not norm.isfinite():
            raise ValueError("Nonfinite training")
        if i >= p.WARMUP:
            timings.append(elapsed)
            if len(timings) % 25 == 0:
                print(
                    name,
                    len(timings),
                    "updates",
                    round(sum(timings) * 1000 / len(timings), 2),
                    "ms mean",
                    flush=True,
                )
    start = perf_counter()
    score = p.selection_score(net, windows, data, audit, micro, budget)
    torch.cuda.synchronize()
    val = perf_counter() - start
    if not math.isfinite(score):
        raise ValueError("Nonfinite validation")
    x = data["selection"].inputs.take(slice(0, min(micro, 32)))
    cd_smoke.invariants(net, x)
    io = checkpoint_io(root / "probe.pt", name, net, opt, x, decoder, audit["stats"])
    # Coverage is an implementation gate, not a comparison of validation skill.
    with torch.no_grad():
        route = net(*data["train"].inputs.take(order[: min(micro, 256)])).diagnostics
        count = int(route.shell.any(1).sum())
        if route.defect.max() > 1e-4 or (name[-1] in "45" and count == 0):
            raise ValueError("No working conservative branch on probe batch")
    return {
        "node": node,
        "parameters": sum(x.numel() for x in net.parameters()),
        "microbatch": micro,
        "warmups": p.WARMUP,
        "steps": len(timings),
        "updates_s": timings,
        "panel_s": panel_s,
        "validation_s": val,
        "checkpoint": io,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
        "shell_windows": count,
        "coverage_windows": min(micro, 256),
        "max_defect": float(route.defect.max()),
        **p.estimates(timings, val, io, panel_s, n),
    }


def profile(root, node, payload, budget):
    probes = {}
    for name in plan.probe_arms(node):
        failed = []
        for micro in (256, 128, 64, 32, 16):
            budget.check()
            gc.collect()
            torch.cuda.empty_cache()
            print("Profiling", name, micro, flush=True)
            try:
                row = measure(root, node, name, micro, *payload, budget)
            except torch.cuda.OutOfMemoryError:
                print("OOM", name, micro, flush=True)
                failed.append(micro)
                continue
            probes[name] = {**row, "oom": failed}
            atomic_json(root / "profile.json", probes)
            print(name, "projected epoch seconds", row["epoch_estimate_s"], flush=True)
            break
        else:
            raise RuntimeError("No viable microbatch")


def train(root, node, payload, budget, spec, sha):
    for key in spec["plan"]["shards"][str(node)]:
        path = root / key
        meta = plan.metadata(spec, key, sha)
        if not (path / "scores.json").exists():
            budget.select(key)
            cd_fit.training(path, meta, *payload, budget, "cuda")
            cd_fit.evaluate(path, meta, *payload, budget, "cuda")
            budget.check()
            budget.select("setup")
        row = m_fit.verified(path, meta)
        print("Verified", key, "shell windows", row["shell_windows"], flush=True)


def run(phase, node, run_id, deadline):
    base = plan.BASE / run_id
    root = base / f"{phase}{node}" / "campaign"
    root.mkdir(exist_ok=True, parents=True)
    with FileLock(root / "worker.lock", timeout=0):
        current = p.configure()
        current["cd_software"] = plan.inputs()
        spec = None
        limits = {}
        bound = plan.SETUP
        if phase == "train":
            spec = b.read(base / "plan.json")
            sha = digest(base / "plan.json")
            sealed = spec["plan"]
            if (
                spec["run"] != run_id
                or current != spec["fingerprint"]
                or sealed != plan.admit(spec["profiles"], sealed["prior"])
            ):
                raise ValueError("Unverified plan")
            limits = {key: sealed["fits"][key] for key in sealed["shards"][str(node)]}
            bound = sealed["seconds"][str(node)]
            current = {"fingerprint": sha, "node": node, "keys": list(limits)}
        if not math.isfinite(deadline) or not 0 < deadline - time.time() <= bound:
            raise ValueError("Outside reservation")
        path = root / "campaign.json"
        if path.exists() and b.read(path) != current:
            raise ValueError("Changed campaign")
        atomic_json(path, current)
        budget = Quota(root / "budget.json", deadline, limits)
        try:
            budget.check()
            payload = p.datasets("cuda")
            cd_data.attach(payload[2], payload[1])
            if phase == "probe":
                profile(root, node, payload, budget)
            else:
                train(root, node, payload, budget, spec, sha)
        finally:
            budget.flush()
        print("Campaign complete", flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("probe", "train"))
    parser.add_argument("node", type=int, choices=plan.NODES)
    parser.add_argument("run")
    parser.add_argument("deadline", type=float)
    args = parser.parse_args()
    if not args.run.isdecimal():
        raise ValueError("Invalid run")
    run(args.phase, args.node, args.run, args.deadline)
