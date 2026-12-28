"""Reduce a verified pilot readback to public performance and numerical checks."""

import argparse
import csv
import itertools
import json
from pathlib import Path

import numpy as np
from score import group, report
from trial import (
    FIELDS,
    TIMERS,
    digest,
    relative,
    require,
    verify_diffusion,
    verify_grids,
    verify_step,
    verify_work,
)


def load(root, name, reference, start, target):
    folder = root / name
    r = json.loads((folder / "result.json").read_bytes())
    require(r["job"] == name and not r["profiled"], "not an unprofiled trial")
    require(r["log_sha256"] == digest(folder / "solver.log"), "changed log")
    initial = np.load(folder / "initial.npy", allow_pickle=False)
    gap = relative(initial, reference)
    require(np.all(gap < 1e-10) and np.allclose(gap, r["initial_l2"], rtol=1e-10, atol=0), "start")
    require(r["final_sha256"] == digest(folder / "final.npy"), "changed fields")
    final = np.load(folder / "final.npy", allow_pickle=False)
    require(final.shape == reference.shape and np.isfinite(final).all(), "endpoint")
    now = window = start
    steps = caps = 0
    replay = []
    counts = timers = diffusion = grids = None
    warm = 8 if r["limit"] and r["mode"] in (0, 1) else 0
    ready = done = False
    for line in (folder / "solver.log").read_text().splitlines():
        if not line.startswith("PILOT "):
            continue
        _, event, *values = line.split()
        require(not done, "record after endpoint")
        if event == "replay":
            require(not ready and values[:2] == [str(len(replay)), "1"], "flux replay")
            replay.append(list(map(float, values[2:])))
        elif event == "ready":
            require(not ready and len(replay) == 2, "start sequence")
            require(list(map(float, values)) == [r["mode"], r["limit"], start], "start parameters")
            ready = True
        elif event == "step":
            require(ready and counts is None, "unexpected update")
            steps += 1
            now, capped = verify_step(values, steps, now, start, target)
            caps += capped
            if steps == warm:
                window = now
        elif event == "counters":
            require(ready and counts is None, "counter sequence")
            counts = verify_work(values, steps - warm)
        elif event == "timers":
            require(counts and timers is None, "timer sequence")
            timers = dict(zip(TIMERS, map(float, values), strict=True))
            require(all(0 < t < 3600 for t in timers.values()), "invalid timer")
        elif event == "diffusion":
            require(timers and diffusion is None, "dispatch sequence")
            diffusion = verify_diffusion(values, r["mode"], counts["rhs"])
        elif event == "grids":
            require(diffusion and grids is None, "grid sequence")
            grids = verify_grids(values, r["mode"], counts["rhs"])
        elif event == "done":
            frame = 900000 + r["limit"] if r["limit"] else 506
            require(timers and list(map(float, values)) == [frame, now], "done")
            done = True
        else:
            raise ValueError(f"Unknown event: {event}")
    require(done and counts.items() <= r.items(), "work")
    require(
        (diffusion is not None) == (r["mode"] in (10, 11, 12, 20, 21, 22))
        and diffusion == r.get("diffusion")
        and (grids is not None) == (r["mode"] in (20, 21, 22))
        and grids == r.get("grids"),
        "dispatch",
    )
    require(replay == r["replay"] and timers == r["timers"], "timings")
    require(
        now == r["final_s"] and (now - window) * 1e6 == r["elapsed_us"] and caps == r["caps"], "time"
    )
    require(steps == r["limit"] if r["limit"] else now == target, "wrong endpoint")
    row = {
        "trial": name,
        "mode": {
            0: "stock",
            1: "grid",
            10: "stock",
            11: "direct",
            12: "audit",
            20: "direct",
            21: "combined",
            22: "audit",
        }[r["mode"]],
        **counts,
        "caps": caps,
        "us": r["elapsed_us"],
        "wall_s": r["wall_s"],
        "init_s": r["init_s"],
        "ack_s": r["ack_s"],
        "replay_stock_s": sum(x for x, _ in replay),
        "replay_grid_s": sum(y for _, y in replay),
        "start_max_rel_l2": max(r["initial_l2"]),
        **{k + "_s": timers[k] for k in TIMERS},
    }
    if diffusion:
        row.update(direct_calls=sum(diffusion[3:5]), audited_calls=sum(diffusion[5:]))
    if grids:
        row.update(small_calls=grids[1], audited_flux=grids[2])
    return row, final


def discrepancies(finals):
    # Symmetric relative L2; keep a zero denominator visible.
    for i, field in enumerate(FIELDS):
        for part in ("dg", "y_mean", "fluctuation"):
            values = {}
            for name, a in finals.items():
                x = a[i]
                if part != "dg":
                    x = x[..., 0]
                    avg = x.mean(axis=1, keepdims=True)
                    x = avg if part == "y_mean" else x - avg
                values[name] = x
            for a, b in itertools.combinations(values, 2):
                x, y = values[a], values[b]
                denom = np.sqrt((np.sum(x * x) + np.sum(y * y)) / 2)
                require(denom > 0, "zero field scale")
                yield {
                    "a": a,
                    "b": b,
                    "field": field,
                    "part": part,
                    "relative_l2": np.sqrt(np.sum((x - y) ** 2)) / denom,
                }


def profile(root, gpu):
    """Only allowlisted Nsight Systems counters; never emit commands or raw traces."""
    folder = root / f"trace0-{gpu}"
    trial = json.loads((folder / "result.json").read_bytes())
    require(trial["profiled"] and trial["mode"] == gpu - 6 and trial["steps"] == 4, "profile")
    reports = {
        "cuda_gpu_kern": [
            "gkyl_hyper_dg_advance_cu_kernel",
            "gkyl_gk_collisionless_flux_surf_conf_cu_kernel",
            "gkyl_gk_collisionless_flux_surf_surfvpar_cu_kernel",
            "gkyl_mom_calc_advance_cu_ker",
            "gkyl_gk_maxwellian_proj_on_basis_f_quad_ker",
        ],
        "cuda_api": [
            "cudaDeviceSynchronize",
            "cudaLaunchKernel",
            "cudaMemcpy2DAsync",
            "cudaMalloc",
            "cudaFree",
        ],
    }
    for key, names in reports.items():
        lines = (folder / f"{key}_sum.csv").read_text().splitlines()
        i = next(i for i, line in enumerate(lines) if line.startswith("Time (%),"))
        data = list(csv.DictReader(lines[i:]))
        total = sum(int(r["Total Time (ns)"]) for r in data)
        for name in names:
            (row,) = [r for r in data if r["Name"].split("(")[0] == name]
            count = int(row.get("Instances") or row["Num Calls"])
            if "collisionless_flux" in name:
                require(count == trial["flux_calls"], "trace grid coverage")
            yield {
                "mode": ["stock", "grid"][trial["mode"]],
                "rhs": trial["rhs"],
                "report": key,
                "name": name,
                "calls": count,
                "ns": int(row["Total Time (ns)"]),
                "report_ns": total,
            }


def diffusion_rows(name, lines):
    """Keep the isolated diffusion screen out of solver timings."""
    records = iter(line.split() for line in lines if line.startswith("DIFF "))
    rows = []
    for i, species in enumerate(("elc", "ion")):
        changes = set()
        for threads in (64, 128, 256):
            record = next(records, [])
            require(record[:4] == ["DIFF", "check", str(i), str(threads)], "missing diffusion check")
            rhs, cfl = map(int, record[4:])
            require(0 < rhs <= 1327104 * 48 and 0 < cfl <= 1327104, "diffusion parity")
            changes.add((rhs, cfl))
        require(len(changes) == 1, "inconsistent diffusion outputs")
        for rep in range(8):
            record = next(records, [])
            require(record[:4] == ["DIFF", "seconds", str(i), str(rep)], "missing diffusion timing")
            times = dict(
                zip(("stock_s", "t64_s", "t128_s", "t256_s"), map(float, record[4:]), strict=True)
            )
            require(all(0 < t < 10 for t in times.values()), "invalid diffusion timing")
            rows.append(
                {
                    "trial": name,
                    "species": species,
                    "rep": rep,
                    "changed_rhs": rhs,
                    "changed_cfl": cfl,
                    **times,
                }
            )
    require(next(records, None) is None, "extra diffusion record")
    return rows


def export(path, rows):
    with path.open("x", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="verified private readback")
    parser.add_argument("reference", type=Path, help="preserved original H100 start .npy")
    parser.add_argument("times", type=Path, help="JSON with the two exact clocks in times[]")
    parser.add_argument("output", type=Path, help="new public aggregate directory")
    parser.add_argument("--diffusion", type=Path, help="separate verified operator replay readback")
    args = parser.parse_args()
    marker = json.loads((args.root / "meta/complete.json").read_bytes())
    require(marker["success"], "incomplete run")
    reference = np.load(args.reference, allow_pickle=False)
    start, target = json.loads(args.times.read_bytes())["times"]
    plan = {f"s{r}-{g}": ((r + g) % 2, 40) for r in range(2) for g in range(6)}
    if any(v["job"].startswith("full-") for v in marker["results"]):
        plan.update({f"full-{g}": (g % 2, 0) for g in range(8)})
    require(
        sorted(v["job"] for v in marker["results"] if v.get("ok") and not v["job"].startswith("trace"))
        == sorted(plan),
        "coverage",
    )
    rows, finals = {}, {}
    for name, (mode, limit) in plan.items():
        r = json.loads((args.root / name / "result.json").read_bytes())
        require((r["mode"], r["limit"]) == (mode, limit), "placement")
        row, final = load(args.root, name, reference, start, target)
        rows[name] = row
        if not limit:
            finals[name] = final
    pairs = list(discrepancies(finals))
    successful = {v["job"] for v in marker["results"] if v.get("ok")}
    traces = [r for g in (6, 7) if f"trace0-{g}" in successful for r in profile(args.root, g)]
    diffusion = []
    if args.diffusion:
        require(json.loads((args.diffusion / "complete.json").read_bytes())["success"], "failed replay")
        for name in ("diff-0", "diff-1"):
            row, _ = load(args.diffusion, name, reference, start, target)
            require(row["steps"] == 4 and row["mode"] == "stock", "unexpected replay controls")
            lines = (args.diffusion / name / "solver.log").read_text().splitlines()
            diffusion.extend(diffusion_rows(name, lines))
    args.output.mkdir(exist_ok=False)
    if diffusion:
        export(args.output / "diffusion.csv", diffusion)
    if traces:
        export(args.output / "profile.csv", traces)
    export(args.output / "trials.csv", list(rows.values()))
    if pairs:
        export(args.output / "pairs.csv", pairs)
        report(group(rows, True), True)
    report(group(rows, False), False)


if __name__ == "__main__":
    main()
