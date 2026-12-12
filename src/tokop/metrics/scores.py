import numpy as np
import torch

from tokop.data.windows import PROFILES, Windows, normalization


def masked_loss(pred, target):
    valid = torch.isfinite(target)
    count = valid.sum(dim=(0, 1, 2))
    if (count == 0).any():
        raise ValueError("Missing signal in batch")
    error = torch.where(valid, pred - torch.nan_to_num(target), 0)
    return (error.square().sum(dim=(0, 1, 2)) / count).mean()


def baseline(w, stats, kind):
    mean, _ = normalization(stats, PROFILES)
    if kind == "persistence":
        last = np.where(w.profile_x_mask, w.profile_x, mean)
    elif kind == "mean":
        last = np.broadcast_to(mean, w.profile_x.shape)
    else:
        raise ValueError(kind)
    return np.broadcast_to(last[:, None], w.target_y.shape)


def score(w: Windows, pred, stats, official=False, *, evaluator_std=None):
    """Independent hierarchy: equal windows per signal, signals per shot, then shots."""
    if not np.isfinite(pred).all() or pred.shape != w.target_y.shape:
        raise ValueError("Invalid prediction")
    _, std = normalization(stats, PROFILES)
    mse = np.nanmean((pred - w.target_y) ** 2, axis=(1, 2))
    shots = np.unique(w.shot_id)
    rmse = np.stack([mse[w.shot_id == sid].mean(0) ** 0.5 for sid in shots])
    per_shot = (rmse / std).mean(-1)
    result = {
        "nrmse": float(per_shot.mean()),
        "per_shot": dict(zip(map(str, shots), per_shot.tolist())),
        "mean_shot_rmse": rmse.mean(0).tolist(),
    }
    if evaluator_std is not None:
        # Portable campaign: the pinned upstream evaluator uses random-split scales.
        scales = np.asarray(evaluator_std)
        if official or scales.shape != (2,) or not np.all(np.isfinite(scales) & (scales > 0)):
            raise ValueError("Invalid evaluator scales or ambiguous scorer")
        values = (rmse / scales).mean(-1)
        result.update(
            temporal_scale_nrmse=result["nrmse"],
            nrmse=float(values.mean()),
            per_shot=dict(zip(map(str, shots), values.tolist(), strict=True)),
        )
    if official:
        from tokop.data.tokamark import upstream_scores

        result["temporal_scale_nrmse"] = result["nrmse"]
        result.update(upstream_scores(w, pred, rmse))
    return result


def error_breakdown(w, pred, persistence):
    def rmse(values, dims):
        counts = np.isfinite(values).sum(axis=dims)
        sums = np.nansum(values**2, axis=dims)
        rmse = np.sqrt(sums / counts.clip(min=1))
        return {"rmse": np.where(counts, rmse, None).tolist(), "valid": counts.tolist()}

    errors = pred - w.target_y
    # Change errors use only channels observed at both origin and target.
    origin = w.profile_x[:, None]
    change = (pred - origin) - (w.target_y - origin)
    base_change = (persistence - origin) - (w.target_y - origin)
    return {
        "by_channel": rmse(errors, (0, 1)),
        "by_lead": rmse(errors, (0, 2)),
        "change": rmse(change, (0, 1, 2)),
        "persistence_change": rmse(base_change, (0, 1, 2)),
        "valid_targets": w.target_mask.sum(axis=(0, 1, 2)).tolist(),
    }


def paired(a, b, seed=17, repeats=10000):
    if a.keys() != b.keys() or not a:
        raise ValueError("Need identical nonempty shot cohorts")
    diff = np.array([a[k] - b[k] for k in sorted(a)])
    draws = np.random.default_rng(seed).choice(diff, (repeats, len(diff))).mean(1)
    return {
        "n_shots": len(diff),
        "delta": float(diff.mean()),
        "ci95": np.quantile(draws, [0.025, 0.975]).tolist(),
        "worse_shots": [k for k in a if a[k] > b[k]],
    }
