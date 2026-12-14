"""Training, checkpoint inference and auditable validation outputs."""

import json
import platform
import time
from pathlib import Path

import numpy as np
import torch

from tokop.data.windows import PROFILES, features, normalization
from tokop.metrics.scores import baseline, error_breakdown, masked_loss, paired, score
from tokop.models.operator import Operator


def save_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, allow_nan=False, indent=2) + "\n")


def inputs(w, stats, config):
    return features(w, stats, config["protocol"], config["zero_actuators"])


@torch.no_grad()
def predict(model, tensors, stats, batch_size, device):
    model.eval()
    forecast = []
    for i in range(0, len(tensors[0]), batch_size):
        batch = [t[i : i + batch_size].to(device) for t in tensors]
        forecast.append(model(*batch).cpu())
    mean, std = normalization(stats, PROFILES)
    return torch.cat(forecast).numpy() * std + mean


def build_model(name, architecture=None):
    if name == "cnn_lstm":
        if architecture:
            raise ValueError("CNN+LSTM uses its fixed pilot architecture")
        from tokop.models.direct import Direct

        return Direct()
    return Operator(name, **(architecture or {}))


def load_model(checkpoint, device):
    ckpt = torch.load(checkpoint, map_location=device, weights_only=True)
    model = build_model(ckpt["model"], ckpt["config"].get("architecture")).to(device)
    model.load_state_dict(ckpt["weights"])
    return model, ckpt


def update(model, optimizer, batch, target, clip_norm):
    optimizer.zero_grad(set_to_none=True)
    loss = masked_loss(model(*batch), target)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), clip_norm, error_if_nonfinite=True)
    optimizer.step()
    return loss.item()  # Synchronizes CUDA; also used by the budget probe.


def fit(train, val, stats, cfg, out, *, model_name, seed, device, cohort):
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    model = build_model(model_name, cfg.get("architecture")).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["learning_rate"])
    mean, std = normalization(stats, PROFILES)
    train_x, val_x = inputs(train, stats, cfg), inputs(val, stats, cfg)
    target = torch.tensor((train.target_y - mean) / std, dtype=torch.float32)
    batch_size = cfg["batch_size"]
    meta = {
        "model": model_name,
        "config": cfg,
        "seed": seed,
        "cohort": cohort,
        "stats": stats,
        "parameters": sum(p.numel() for p in model.parameters()),
        "train_shots": len(set(train.shot_id)),
        "train_windows": len(target),
        "valid_train": train.target_mask.sum(axis=(0, 1, 2)).tolist(),
    }
    out.mkdir(parents=True, exist_ok=True)
    print(f"{model_name}: {meta['parameters']} parameters, {len(target)} train windows", flush=True)
    curve, updates = [], []
    best, last = np.inf, 0
    start = time.perf_counter()
    for epoch in range(1, cfg["epochs"] + 1):
        train_start = time.perf_counter()
        model.train()
        losses = []
        for idx in torch.randperm(len(target), generator=generator).split(batch_size):
            step_start = time.perf_counter()
            batch = [t[idx].to(device) for t in train_x]
            losses.append(update(model, optimizer, batch, target[idx].to(device), cfg["clip_norm"]))
            # loss.item() synchronizes the device. Time full batches only.
            if len(idx) == batch_size:
                updates.append(time.perf_counter() - step_start)
        val_start = time.perf_counter()
        forecast = predict(model, val_x, stats, batch_size, device)
        metrics = score(val, forecast, stats, official=cohort["type"] == "mast")
        err = metrics["nrmse"]
        curve.append(
            {
                "epoch": epoch,
                "train_loss": float(np.mean(losses)),
                "val_nrmse": err,
                "train_seconds": val_start - train_start,
                "val_seconds": time.perf_counter() - val_start,
            }
        )
        print(
            f"{model_name} seed={seed} epoch {epoch}: loss {np.mean(losses):.5f}, val NRMSE {err:.6f}",
            flush=True,
        )
        save_json(out / "curve.json", curve)
        if err < best:
            best, last = err, epoch
            torch.save(dict(**meta, epoch=epoch, weights=model.state_dict()), out / "best.pt")
        elif epoch - last >= cfg["patience"]:
            break
    resource = {
        "device": device,
        "machine": platform.machine(),
        "threads": torch.get_num_threads(),
        "precision": "float32",
        "torch": str(torch.__version__),
        "fit_seconds": time.perf_counter() - start,
    }
    warm = updates[5:105]
    if warm:
        resource.update(
            warm_updates=len(warm),
            median_step_seconds=float(np.median(warm)),
            p95_step_seconds=float(np.quantile(warm, 0.95)),
        )
    save_json(out / "training.json", dict(**meta, best_epoch=last, resources=resource))
    return evaluate(out / "best.pt", val, device, out, cohort)


def evaluate(checkpoint, val, device, out, cohort):
    model, ckpt = load_model(checkpoint, device)
    if any(ckpt["cohort"].get(k) != cohort.get(k) for k in ("type", "split", "task", "val_sha256")):
        raise ValueError("Checkpoint does not match this validation cohort")
    cfg, stats = ckpt["config"], ckpt["stats"]
    tensors = inputs(val, stats, cfg)
    start = time.perf_counter()
    pred = predict(model, tensors, stats, cfg["batch_size"], device)
    seconds = time.perf_counter() - start
    return record(
        out,
        val,
        pred,
        stats,
        ckpt["cohort"],
        ckpt["model"],
        protocol=cfg["protocol"],
        zero_actuators=cfg["zero_actuators"],
        inference_seconds=seconds,
        device=device,
        epoch=ckpt["epoch"],
    )


def record(out, val, pred, stats, cohort, name, **details):
    real = cohort["type"] == "mast"
    metrics = score(val, pred, stats, official=real)
    persist = baseline(val, stats, "persistence")
    ref = score(val, persist, stats, official=real)
    metrics.update(
        model=name,
        cohort=cohort,
        windows=len(pred),
        **details,
        units=["eV", "release n_e (SI scale inferred)" if real else "m^-3"],
        persistence_nrmse=ref["nrmse"],
        vs_persistence=paired(metrics["per_shot"], ref["per_shot"]),
        **error_breakdown(val, pred, persist),
    )
    save_json(out / "metrics.json", metrics)
    samples = out / "predictions"
    samples.mkdir(exist_ok=True)
    for sid in np.unique(val.shot_id):
        idx = val.shot_id == sid
        np.savez_compressed(
            samples / f"{sid}.npz",
            shot_id=sid,
            window_index=val.window_index[idx],
            t0=val.t0[idx],
            coords=val.channel_coords[idx],
            target_t=val.target_t[idx],
            pred=pred[idx],
            target=val.target_y[idx],
            mask=val.target_mask[idx],
            initial=val.profile_x[idx],
            units=metrics["units"],
        )
    plot_example(out, val, pred, persist, metrics)
    print(f"{cohort['type']} {name}: {metrics['nrmse']:.6f}; persistence {ref['nrmse']:.6f} -> {out}")
    return metrics


def plot_example(out: Path, w, pred, persist, metrics):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    comparison = metrics["vs_persistence"]
    failures = comparison["worse_shots"]
    sid = int(failures[0]) if failures else w.shot_id[0]
    idx = np.flatnonzero(w.shot_id == sid)
    i = idx[np.argmax(w.target_mask[idx, -1].sum(axis=(1, 2)))]
    fig, axes = plt.subplots(2, 1, figsize=(7, 5), sharex=True, layout="constrained")
    for j, ax in enumerate(axes):
        for y, label in ((persist, "persistence"), (pred, metrics["model"]), (w.target_y, "observed")):
            ax.plot(w.channel_coords[i], y[i, -1, :, j], label=label)
        ax.set_ylabel(metrics["units"][j])
    axes[0].legend(fontsize=8)
    axes[1].set_xlabel(w.geometry_provenance[i])
    label = "persistence wins on shot" if failures else "example"
    fig.suptitle(f"{metrics['cohort']['type']}: {sid}, window {w.window_index[i]}, lead 10 ({label})")
    fig.savefig(out / "profile.png", dpi=120)
    plt.close(fig)
