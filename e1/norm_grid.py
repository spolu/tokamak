"""E5 loss sweep: read checkpoints only, two independent live FP32 physics workers."""

import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

import grid_path
import xxl_norms as norms
from forecast import data, e5_inputs, e5_probe, exports, fit, startup, training
from forecast.e5_inputs import require
from freerun import e5_replay, inputs, runner


def read(path):
    return json.loads(path.read_bytes())


def configure(gpu):
    require(
        gpu in norms.EVALUATORS
        and os.environ["CUDA_VISIBLE_DEVICES"] == str(gpu)
        and torch.cuda.device_count() == 1
        and "H100" in torch.cuda.get_device_name(),
        "Wrong evaluator assignment",
    )
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


@torch.inference_mode()
def probe(gpu, guard):
    """FP32 one-trajectory timing. No validation inputs, optimization or saved model."""
    configure(gpu)
    host = e5_probe.Host(Path("cache/train220"), torch.device("cuda"))
    torch.manual_seed(17)
    model = norms.build("xxl").eval().cuda()
    h, g, c, _ = host.batch([gpu], [100])
    for i in range(136):
        guard()
        if i == 8:
            start = time.monotonic()
        pred = model(h, g, c)
        require(
            pred.dtype == torch.float32 and not runner.stop_reason(pred[0].cpu().numpy()),
            "FP32 probe",
        )
        # Reset periodically to avoid treating an untrained model as a simulator.
        if (i + 1) % 4:
            h = torch.cat((h[:, 1:], pred[:, None]), dim=1)
        else:
            h, g, c, _ = host.batch([gpu], [100 + i])
    return {
        "gpu": gpu,
        "steps": 128,
        "fps": 128 / (time.monotonic() - start),
        "peak": torch.cuda.max_memory_allocated(),
    }


def load_model(folder, run, step, sha, revision, scales, markers, stream):
    path = folder / f"recover/{step:06}.pt"
    require(exports.digest(path) == sha, "Checkpoint digest")
    state = torch.load(path, weights_only=True, map_location="cpu")
    identity = state["identity"]
    settings = identity["settings"]
    require(
        state["step"] == state["scheduler"]["last_epoch"] == step
        and state["world"] == settings["world"] == 2
        and state["run"] == settings["run"] == run
        and state["draw_sha256"] == stream["draw_sha256"]
        and hashlib.sha256(json.dumps(state["sampler"], sort_keys=True).encode()).hexdigest()
        == stream["sampler"]
        and tuple(settings["devices"]) == norms.DEVICES[run]
        and settings["startup"] == startup.policy(180783)
        and settings["updates"] == norms.schedule(run).updates
        and tuple(settings["validation_markers"]) == markers
        and json.loads(json.dumps(identity)) == read(folder / "identity.json"),
        "Checkpoint identity",
    )
    model = norms.build("xxl")
    require(
        training.contract(model, scales, revision=revision, settings=settings) == identity,
        "Wrong model or scales",
    )
    model.load_state_dict(state["model"], strict=True)
    require(all(torch.isfinite(p).all() for p in model.parameters()), "Nonfinite parameters")
    model.endpoint = run, sha
    return model.eval()


def window(record, run, mode, checkpoint, step):
    """Keep the matched final window or the failed prefix's last frames, never a partial score."""
    count = len(record["frame"])
    failed = str(record["failure"])
    origin = 0 if mode == "cold" else len(run.frame) - 101
    expected = len(run.frame) - 1 - origin
    sl = slice(origin + 1, origin + count + 1)
    require(
        str(record["sid"]) == run.case.sid
        and str(record["marker"]) == run.marker_sha256
        and str(record["sha256"]) == checkpoint
        and int(record["origin"]) == origin
        and failed in ("", "nonfinite", "runaway")
        and 1 <= count <= expected
        and int(record["failed_lead"]) == (count if failed else 0)
        and (failed or count == expected)
        and np.array_equal(record["frame"], run.frame[sl])
        and np.array_equal(record["time_s"], run.time_s[sl])
        and record["standardized"].shape == (count, 9, *data.GRID),
        "Trajectory identity, clock or coverage",
    )
    reduced = dict(record, generated=count, optimizer_step=step)
    for field in ("frame", "time_s", "revision", "standardized"):
        if field in record:
            reduced[field] = record[field][-100:].copy()
    return reduced


def score(gpu, run, step, ticket, samples, panel, scale, dest, publish, guard):
    start = time.time()
    folder = Path("panel/fit") / run
    sha = ticket["sha256"]
    terminal = ticket["terminal"]
    require((ticket["run"], ticket["step"]) == (run, step), "Wrong panel ticket")
    monitor = read(folder / f"monitor/{step:06}.json")["curve"]
    require(monitor["checkpoint_sha256"] == sha and monitor["step"] == step, "Unmatched monitor")
    if terminal:
        require(
            read(folder / "selection.json")["terminal"]["checkpoint_sha256"] == sha,
            "Terminal checkpoint",
        )
    model = load_model(
        folder,
        run,
        step,
        sha,
        os.environ["E5_REV"],
        panel.scales,
        panel.validation,
        read(Path("draws.json"))[str(step)],
    )
    if not terminal:
        model.cuda()
    result = {
        "run": run,
        "step": step,
        "checkpoint": sha,
        "gpu": gpu,
        "terminal": terminal,
        "start": start,
    }
    for mode in ("warm", "cold"):
        rows = []
        for sample, geo in samples:
            guard()
            sid = sample.case.sid
            if terminal:
                path = folder / mode / (sid + ".npz")
                with np.load(path, allow_pickle=False) as z:
                    rec = dict(z)
            elif mode == "warm":
                rec = runner.replay(model, panel, sample, guard)
            else:
                rec = e5_replay.cold(model, sample, panel, guard)
            require(str(rec["checkpoint"]) == run, "Wrong model")
            record = window(rec, sample, mode, sha, step)
            del rec
            if not terminal:
                path = dest / mode / (sid + ".npz")
                runner.save(path, record)
                publish(path)
            row = {
                "sid": sid,
                "marker": sample.marker_sha256,
                "generated": int(record["generated"]),
                "failure": str(record["failure"]),
                "sha256": exports.digest(path),
            }
            if not row["failure"]:
                x = grid_path.physical(record["standardized"], panel.scales.fields)
                row.update(grid_path.metrics(x, geo, scale, warm=mode == "warm"))
                del x
            rows.append(row)
        result[mode] = rows
        print(
            "grid",
            gpu,
            run,
            step,
            mode,
            "scored",
            len(rows),
            "stops",
            sum(bool(r["failure"]) for r in rows),
            flush=True,
        )
    result["seconds"] = time.time() - start
    fit.write_json(dest / "scores.json", result)
    publish(dest / "scores.json")


def evaluate(gpu, guard, publish):
    configure(gpu)
    scale = grid_path.reference_scale()
    scales = e5_inputs.restore_scales(read(Path("cache/scales.json")))
    pins = read(Path("pin.json"))["runs"]
    markers = tuple(pins[c.prefix]["sha256"] for c in exports.cohort("validation"))
    panel = inputs.Panel(scales, markers, {})
    samples = []
    for case in exports.cohort("validation"):
        guard()
        sample = panel.load(Path("inputs"), case)
        with np.load(Path("inputs") / case.prefix / "core/geometry.npz", allow_pickle=False) as g:
            samples.append((sample, dict(g)))
    queue = Path("panel/queue")
    todo = [(name, step) for owner, name, step in norms.assignments() if owner == gpu]
    while todo:
        guard()
        for name, step in todo.copy():
            ready = queue / name / f"{step:06}.json"
            done = queue / name / "done.json"
            if ready.is_file():
                dest = Path("panel/grid") / name / f"{step:06}"
                dest.mkdir(parents=True, exist_ok=False)
                score(gpu, name, step, read(ready), samples, panel, scale, dest, publish, guard)
                todo.remove((name, step))
                break
            if done.is_file():
                end = read(done)["step"]
                require(
                    end in norms.schedule(name).select_at and step > end,
                    "Missing checkpoint ticket",
                )
                todo.remove((name, step))
        else:
            if todo:
                time.sleep(3)
