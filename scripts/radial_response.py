"""Frozen NBI events: reconstruct six pre-onset frames and evaluate spatial response."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import yaml

from tokop.data.full import DATA, REPORT, ROOT
from tokop.data.source import RAW, digest, store_digest, upstream
from tokop.data.tokamark import loader
from tokop.data.windows import PROFILES, Windows
from tokop.metrics.pulses import RULES, band, beam_events, outcomes
from tokop.run import inputs, load_model, predict

PRIVATE = ROOT.parent / "followup"
PUBLIC = Path("artifacts/followup")
CFG = yaml.safe_load(RULES.read_text())
PLAN = yaml.safe_load(Path("configs/followup.yaml").read_text())
SEEDS = PLAN["seeds"]


def cases(kind):
    audit = json.loads((REPORT / "audit.json").read_text())
    path = DATA / f"{kind}.npz"
    if digest(path) != audit["sha256"][path.name] or digest(RULES) != audit["protocol_sha256"]:
        raise ValueError("Changed cohort or event rules")
    with np.load(path) as arrays:
        return Windows(**{k: arrays[k] for k in arrays.files if k != "history"}), arrays["history"]


def reconstruct(w, kind, old, manifest):
    ids = w.shot_id.tolist()
    if not set(ids) <= set(manifest["val"][100:]) or len(set(ids)) != len(ids):
        raise ValueError("Expected distinct reporting shots")
    ds = loader(ids)
    ds.test_mode = False
    histories = []
    times = []
    for i, sid in enumerate(ids):
        if (
            store_digest(RAW / f"{sid}.zarr") != manifest["store_sha256"][str(sid)]
            or ds.get_shot_id(idx=i) != sid
        ):
            raise ValueError("Store or order mismatch")
        shot = ds.base[i]
        nbi = shot["summary-power_nbi"]
        te = shot[PROFILES[0]]
        candidates = []
        for label, j, _ in beam_events(nbi["values"].ravel(), CFG):
            if label != kind:
                continue
            t = nbi["time"][j]
            pos = np.searchsorted(te["time"], t - 1e-8)
            if pos >= 6 and abs(te["time"][pos - 1] - w.profile_t[i, 0]) < 1e-7:
                candidates.append((pos, t))
        if len(candidates) != 1:
            raise ValueError(f"{sid}: non-unique alignment")
        pos, t = candidates[0]
        np.testing.assert_allclose(te["time"][pos : pos + 10], w.target_t[i, :, 0], rtol=0, atol=1e-7)
        np.testing.assert_array_equal(te["values"][:, pos : pos + 10].T, w.target_y[i, :, :, 0])
        histories.append(te["values"][:, pos - 6 : pos].T)
        times.append(t)
    h = np.stack(histories)
    np.testing.assert_allclose(band(h, w.channel_coords[0], CFG), old, rtol=0, atol=1e-9)
    return h, np.asarray(times)


def inference(w, kind, label, audit, history):
    predictions = []
    worst = 0
    for seed in SEEDS:
        path = (PRIVATE if label in PLAN["arms"] else ROOT) / "campaign" / f"{label}-{seed}"
        scores = json.loads((path / "scores.json").read_text())
        if digest(path / "best.pt") != scores["checkpoint_sha256"]:
            raise ValueError("Checkpoint changed")
        model, ck = load_model(path / "best.pt", "cpu")
        cfg = ck["config"]
        if cfg["protocol"] != "benchmark_replay" or ck["seed"] != seed or ck["stats"] != audit["stats"]:
            raise ValueError("Wrong replay checkpoint")
        y = predict(model, inputs(w, ck["stats"], cfg), ck["stats"], 256, "cpu")[..., 0]
        if not np.isfinite(y).all():
            raise ValueError("Non-finite predictions")
        y = np.where(w.target_mask[..., 0], y, np.nan)
        predictions.append(y)
        gold = band(w.target_y[..., 0], w.channel_coords[0], CFG)
        estimate = band(y, w.channel_coords[0], CFG)
        for sd in (3, 2, 4):
            ref = scores["pulses"][kind][f"{sd}sd"]
            a, peak, _ = outcomes(gold, history, sd, CFG)
            b, hat, _ = outcomes(estimate, history, sd, CFG)
            timing = {
                str(s): 5 * abs(int(i) - int(j))
                for s, i, j in zip(w.shot_id, a, b, strict=True)
                if i >= 0 and j >= 0
            }
            if timing != ref["arrival_errors_ms"]:
                raise ValueError(f"{label}-{seed}: arrival mismatch")
            err = np.array([ref["peak_errors_eV"][str(s)] for s in w.shot_id])
            worst = max(worst, float(np.max(abs(abs(peak - hat) - err))))
    print(label, kind, "reference band exact timing; max peak discrepancy eV", worst, flush=True)
    if worst > 0.05:
        raise ValueError("Reference peak not reproduced")
    return np.stack(predictions), worst


def prepare(labels):
    upstream()
    audit = json.loads((REPORT / "audit.json").read_text())
    if digest(DATA / "manifest.json") != audit["manifest_sha256"]:
        raise ValueError("Changed audit")
    manifest = json.loads((DATA / "manifest.json").read_text())
    for kind in ("isolated", "sustained"):
        w, old = cases(kind)
        base, onsets = reconstruct(w, kind, old, manifest)
        print(
            kind,
            len(w.shot_id),
            "onset to first output ms",
            np.quantile(1000 * (w.target_t[:, 0, 0] - onsets), [0, 0.5, 1]),
            flush=True,
        )
        np.savez_compressed(
            PRIVATE / f"history-{kind}.npz",
            history=base,
            onsets=onsets,
            ids=w.shot_id,
            cut_offset_ms=1000 * (w.t0 - onsets),
            target_offset_ms=1000 * (w.target_t[:, :, 0] - onsets[:, None]),
        )
        for label in labels:
            pred, diff = inference(w, kind, label, audit, old)
            np.savez_compressed(
                PRIVATE / f"response-{kind}-{label}.npz", pred=pred, max_disc=diff, ids=w.shot_id
            )


if __name__ == "__main__":
    torch.set_num_threads(6)
    parser = argparse.ArgumentParser()
    parser.add_argument("models", nargs="+", choices=PLAN["contrasts"]["maps"])
    prepare(parser.parse_args().models)
