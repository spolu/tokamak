"""Read only the E0 pilot and validation rosters and the completed Deep XL replay."""

import json
import os
from pathlib import Path

import numpy as np

from forecast import data, exports, moment13
from freerun import fidelity, inputs

TERMINAL = "e16eaa79011fb0cab128416df59e9db5c4b22daeb21f6d8422300034cbfbd198"
CHECKPOINT = "5c9c2c0e885f4997e2472397460e2442609f8677624304043fa30e429bdfee5b"
ARCHIVE = Path("dxl5/post")
MODEL = "dxl-mse"


def guard(*paths):
    for path in paths:
        for folder in (path, *path.parents):
            if any(os.path.lexists(folder / k) for k in ("HOLD", "STOP")):
                raise RuntimeError(f"Stopped: {folder}")


def identity(root):
    post = root / ARCHIVE
    guard(post, Path(__file__).resolve().parent, exports.SPLIT.parent / "results/E10/gyrofluid")
    report = post / "terminal-result.json"
    if exports.digest(report) != TERMINAL:
        raise ValueError("Wrong deployment")
    files = json.loads(report.read_bytes())["artifacts"]
    key = MODEL + "/identity.json"
    cfg = post / "evidence" / key
    exports.verify_file(cfg, files[key])
    record = json.loads(cfg.read_bytes())
    if tuple(record["field_order"]) != data.FIELDS or record["history"] != 8:
        raise ValueError("Wrong history or channels")
    return files, record


def check_run(item, marker):
    inputs.origin(item.frame, item.time_s, item.revision)
    if item.marker_sha256 != marker or np.any(np.diff(item.frame[-200:]) != 1):
        raise ValueError("Marker or frame mismatch")


def full(base, case, marker):
    guard(base / case.prefix)
    run = moment13.load(base, case)
    check_run(run, marker)
    return run


def geometry(folder):
    with np.load(folder / "core/geometry.npz", allow_pickle=False) as g:
        return {k: g[k].astype(float) for k in ("jacobgeo", "bmag", "b_i", "x", "y", "z")}


def pilot(root):
    _, cfg = identity(root)
    train = dict(zip(cfg["settings"]["train_ids"], cfg["inputs"], strict=True))
    for case in exports.cohort("pilot"):
        base = root / "inputs"
        item = full(base, case, train[case.sid])
        yield case, geometry(base / case.prefix), item.fields[-100:], item.time_s[-100:]


def warm(root, case, item, files, cfg):
    key = f"{MODEL}/warm/{case.sid}.npz"
    path = root / ARCHIVE / "fields" / key
    guard(path.parent)
    exports.verify_file(path, files[key])
    with np.load(path, allow_pickle=False) as z:
        if (
            str(z["sid"]),
            str(z["marker"]),
            str(z["checkpoint"]),
            str(z["sha256"]),
            str(z["failure"]),
            int(z["failed_lead"]),
            int(z["origin"]),
        ) != (case.sid, item.marker_sha256, MODEL, CHECKPOINT, "", 0, item.frame[-101]):
            raise ValueError("Wrong warm rollout")
        np.testing.assert_array_equal(z["frame"], item.frame[-100:])
        np.testing.assert_array_equal(z["time_s"], item.time_s[-100:])
        transform = cfg["transforms"]["fields"]
        mean, std = (np.array(transform[k])[None, :, None, None, None] for k in ("mean", "std"))
        pred = z["standardized"] * std + mean
    if pred.shape != (100, 9, *data.GRID) or not np.isfinite(pred).all():
        raise ValueError("Wrong warm predictions")
    return pred


def validation(root):
    files, cfg = identity(root)
    cases = exports.cohort("validation")
    receipts, tails = root / "h1/receipts", root / "fig11"
    guard(receipts, tails)
    proofs = fidelity.tails(tails, cases)
    markers = cfg["settings"]["validation_markers"]
    for case, marker in zip(cases, markers, strict=True):
        folder = receipts / case.prefix
        guard(folder, tails / case.sid)
        if inputs.inspect(receipts, case)[0] != marker:
            raise ValueError("Wrong reference marker")
        item = fidelity.window(receipts, tails, case, marker, proofs[case.sid])
        check_run(item, marker)
        ref = item.fields[-100:]
        if case.power == 1.0:
            all_fields = full(root / "eddies/inputs", case, marker)
            np.testing.assert_array_equal(all_fields.fields[-200:, :9], item.fields)
            ref = all_fields.fields[-100:]
        yield case, geometry(folder), ref, item.time_s[-100:], warm(root, case, item, files, cfg)
