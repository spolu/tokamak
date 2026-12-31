"""Evaluation-only recovery of the M 1×1×2 endpoint. Never construct an optimizer."""

import hashlib
import json
import os
import time
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist

from forecast import e5_inputs, e5_panel, e5_probe, e5_repeat, e5_run, exports, fit, training
from forecast.e5_inputs import require
from freerun import e5_replay
from m_pair import Panel

RUN = "m112"
STEP = 400_000
REV = "b4e60900f897904a189559e56c74424c4883cef4"


def read(path):
    return json.loads(path.read_bytes())


def check_state(state, identity, draw, monitor):
    require(
        state["run"] == RUN
        and state["step"] == state["scheduler"]["last_epoch"] == monitor["step"] == STEP
        and state["world"] == len(state["states"]) == 8
        and state["training_s"] == monitor["training_s"]
        and json.loads(json.dumps(state["identity"])) == identity
        and state["draw_sha256"] == draw["draw_sha256"]
        and hashlib.sha256(json.dumps(state["sampler"], sort_keys=True).encode()).hexdigest()
        == draw["sampler"],
        "Wrong terminal state, sampler or clock",
    )


def chronology(folder, plan):
    rows = []
    for s in range(0, STEP + 1, plan.recover_every):
        monitor = read(folder / f"monitor/{s:06}.json")["curve"]
        require(monitor["scope"] == "monitor" and monitor["step"] == s, "Monitor order")
        rows.append(monitor)
        if s in plan.select_at and s < STEP:
            full = read(folder / f"scores/{s:06}.json")["curve"]
            require(
                full["scope"] == "full"
                and full["step"] == s
                and full["checkpoint_sha256"] == monitor["checkpoint_sha256"],
                "Validation order",
            )
            rows.append(full)
            require(not Panel.STOP.triggered(rows), "Missed early stop")
    require(len(rows) == 48 and plan.updates == STEP and plan.batch == 8, "Missing score history")
    return rows


def check_inputs(root, cases, markers, pins, host, scales, rank, guard):
    """Rehash the original E0 files and compare the read-only packed inputs, rank by rank."""
    import numpy as np

    require(len(cases) == len(host.sizes) == len(markers), "Panel lengths")
    for i in range(rank, len(cases), 8):
        guard()
        case = cases[i]
        receipt, objects, _ = e5_inputs.receipt(root, case, pins)
        require(
            receipt.frames == host.sizes[i] and receipt.marker_sha256 == markers[i], "Panel drift"
        )
        for k in ("core/geometry.npz", "core/fields.npy", "extended/fields.npy"):
            exports.verify_file(root / case.prefix / k, objects[k])
        native = e5_run.native(root, case, markers[i])
        np.testing.assert_array_equal(
            host.geo[i].cpu().numpy(), scales.geometry.apply(native.geometry, 0)
        )
        np.testing.assert_array_equal(
            host.ctrl[i].cpu().numpy(), scales.controls.apply(native.controls, 0)
        )
        first = sum(host.sizes[:i])
        for j in range(0, receipt.frames, 32):
            block = scales.fields.apply(native.fields[j : j + 32].astype("f8"), 1)
            cached = host.frames[first + j : first + j + len(block)].numpy()
            require(np.array_equal(cached, block.astype("<f4")), "Packed field mismatch")
        del native
        if rank == 0 and i % 40 == 0:
            print("verified input shard", len(cases), i, flush=True)
    dist.barrier()


def evaluate(folder, dest, expected, publish, guard):
    guard()
    panel = Panel()
    panel.bind(RUN)
    plan = panel.schedule(RUN)
    rank = int(os.environ["LOCAL_RANK"])
    require(
        int(os.environ["RANK"]) == rank
        and int(os.environ["WORLD_SIZE"]) == torch.cuda.device_count() == 8
        and os.environ["CUDA_VISIBLE_DEVICES"] == ",".join(map(str, panel.DEVICES[RUN])),
        "Distributed layout",
    )
    e5_repeat.configure()
    device = torch.device("cuda", rank)
    torch.set_num_threads(2)
    torch.cuda.set_device(device)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    dist.init_process_group("nccl", timeout=timedelta(minutes=20), device_id=device)
    root, cache = Path("inputs"), Path("cache")
    pins = read(Path("input-pin.json"))["runs"]
    identity = read(folder / "identity.json")
    cfg = identity["settings"]
    require(identity["revision"] == REV and cfg["run"] == RUN and cfg["world"] == 8, "Identity")
    for name, digest in cfg["proofs"].items():
        require(exports.digest(Path(name)) == digest, "Training proof mismatch")
    scales = e5_inputs.restore_scales(read(cache / "scales.json"))
    train, valid = e5_panel.training(), exports.cohort("validation")
    valid_markers = tuple(pins[c.prefix]["sha256"] for c in valid)
    require(
        list(valid_markers) == cfg["validation_markers"]
        and tuple(pins[c.prefix]["sha256"] for c in train) == scales.markers,
        "Input roster",
    )
    rows = chronology(folder, plan)
    last = rows[-1]
    path = folder / "recover/400000.pt"
    require(exports.digest(path) == expected == last["checkpoint_sha256"], "Checkpoint digest")
    draw = read(Path("draws.json"))[RUN][str(STEP)]
    state = torch.load(path, map_location="cpu", weights_only=True)
    check_state(state, identity, draw, last)
    torch.manual_seed(plan.seed)
    model = panel.build(RUN).to(device)
    contract = training.contract(model, scales, revision=REV, settings=cfg)
    require(json.loads(json.dumps(contract)) == identity, "Model contract")
    model.load_state_dict(state["model"], strict=True)
    del state
    model.eval()
    model.endpoint = RUN, expected
    train_host, valid_host = [
        e5_probe.Host(cache / k, device, history=4) for k in ("train220", "validation")
    ]
    require(sum(train_host.sizes) == 181003 and sum(valid_host.sizes) == 12656, "Input coverage")

    def record(name, value):
        guard()
        if not rank:
            path = dest / name
            (fit.write_csv if name.endswith(".csv") else fit.write_json)(path, value)
            publish(path)
            print("saved", name, flush=True)

    def score(training_set, h, full):
        host, cases, markers = (
            (train_host, train, scales.markers)
            if training_set
            else (valid_host, valid, valid_markers)
        )
        return e5_run.evaluate(
            model, host, cases, root, scales, markers, guard, horizon=h, full=full
        )

    check_inputs(root, valid, valid_markers, pins, valid_host, scales, rank, guard)
    check_inputs(root, train, scales.markers, pins, train_host, scales, rank, guard)
    # Recovery parity check only. Never publish a replacement monitor or change the weights.
    monitor = read(folder / "monitor/400000.json")
    for key, train_set, h in (("train", True, 1), ("validation", False, 1), ("four", False, 4)):
        require(
            score(train_set, h, False) == monitor[key], "Non-identical recovery monitor: " + key
        )
    if not rank:
        print("exact terminal monitors and cache verified", flush=True)
    start = time.monotonic()
    one, four = score(False, 1, True), score(False, 4, True)
    require(one["origins"] == 12144 and four["origins"] == 12096, "Validation coverage")
    # The original full-scan elapsed time and training peak allocation were never recorded.
    curve = {
        **last,
        "scope": "full",
        "train_loss": None,
        "valid_loss": one["mse"],
        "valid_h4_loss": four["mse"],
        "valid_lead_4": four["lead_mse"][-1],
        "elapsed_s": None,
    }
    rows.append(curve)
    record("scores/400000.json", {"curve": curve, "train": None, "validation": one, "four": four})
    scored = time.monotonic()
    terminal = score(True, 1, True)
    require(terminal["origins"] == 173963, "Training coverage")
    record("terminal_train.json", terminal)
    record("curves.csv", rows)
    record(
        "selection.json",
        {
            "selected": fit.select(rows),
            "terminal": curve,
            "reason": "budget",
            "peak_bytes": None,
            "draws": draw,
            "recovery": {
                "optimizer_updates": 0,
                "monitor_exact": True,
                "validation_s": scored - start,
                "train_scan_s": time.monotonic() - scored,
            },
        },
    )
    dist.barrier()
    limits = read(Path("calibration.json"))
    reports = e5_replay.evaluate(model, root, dest, scales, valid_markers, limits, rank, 8, guard)
    reports = e5_run.gather(reports, valid)
    if not rank:
        for case in valid:
            for kind in ("warm", "cold", "metrics", "physics"):
                guard()
                suffix = "json" if kind == "physics" else "npz"
                publish(dest / kind / f"{case.sid}.{suffix}")
        baseline = read(cache / "persistence.json")["validation"]["mse"]
        record("physics.json", e5_replay.summary(dest, reports, one["mse"], baseline, limits))
    dist.barrier()
    dist.destroy_process_group()
