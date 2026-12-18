"""E1 reset forecasts: reduce over cells and origins, then runs, then fields."""

from dataclasses import dataclass

import numpy as np

from .data import FIELDS, HISTORY, origins
from .stats import require_scales


@dataclass(frozen=True)
class Scores:
    targets: int
    mse: np.ndarray
    mean_mse: np.ndarray
    fluctuation_mse: np.ndarray
    correlation: tuple
    pred_rms: np.ndarray
    truth_rms: np.ndarray
    top10_share: np.ndarray
    switches: int
    switch_contribution: np.ndarray
    transient_targets: int
    transient_contribution: np.ndarray


def score_run(run, scales, predict=None, *, batch=8, predictions=None, history=HISTORY):
    """predict(history, geometry, controls) returns standardized [B,9,X,Y,Z].

    Alternatively provide standardized predictions in eligible-origin order.
    With neither, evaluate persistence in float64 on the exported float32 values.
    """
    offsets = origins(run.frame, history=history)
    if not len(offsets) or batch < 1:
        raise ValueError("No targets or invalid batch size")
    if predictions is not None and (
        predict is not None or predictions.shape != (len(offsets), *run.fields.shape[1:])
    ):
        raise ValueError("Expected one prediction per eligible origin")
    switch = run.revision[offsets] != run.revision[offsets + 1]
    transient = run.frame[offsets + 1] <= 50  # targets through nominal +100 µs
    transient_se = np.zeros(len(FIELDS))
    n = len(offsets) * int(np.prod(run.fields.shape[2:]))
    se, means, fluct, xx, yy, xy, switch_se = np.zeros((7, len(FIELDS)))
    top = np.zeros((len(FIELDS), 10))
    if predict is not None:
        geo = scales.geometry.apply(run.geometry, 0)
        ctrl = scales.controls.apply(run.controls, 0)
    mean = scales.fields.mean[:, None, None, None]
    std = scales.fields.std[:, None, None, None]
    axes = (0, 2, 3, 4)
    for i in range(0, len(offsets), batch):
        t = offsets[i : i + batch]
        truth = (run.fields[t + 1] - mean) / std
        if predictions is not None:
            pred = np.asarray(predictions[i : i + len(t)], dtype=np.float64)
        elif predict is None:
            pred = (run.fields[t] - mean) / std
        else:
            ids = t[:, None] + np.arange(1 - history, 1)
            inputs = scales.fields.apply(run.fields[ids], 2)
            pred = np.asarray(predict(inputs, geo, ctrl), dtype=np.float64)
        if pred.shape != truth.shape or not np.isfinite(pred).all():
            raise ValueError("Invalid prediction")
        error = pred - truth
        squared = error**2
        se += squared.sum(axes)
        switch_se += squared[switch[i : i + len(t)]].sum(axes)
        transient_se += squared[transient[i : i + len(t)]].sum(axes)
        # Binormal y is axis 3. Mean and fluctuation errors are orthogonal.
        means += (error.mean(3) ** 2).sum((0, 2, 3)) * error.shape[3]
        p = pred - pred.mean(3, keepdims=True)
        q = truth - truth.mean(3, keepdims=True)
        fluct += ((p - q) ** 2).sum(axes)
        xx += (p * p).sum(axes)
        yy += (q * q).sum(axes)
        xy += (p * q).sum(axes)
        values = np.moveaxis(squared, 1, 0).reshape(len(FIELDS), -1)
        merged = np.concatenate((top, values), axis=1)
        merged.partition(-10, axis=1)
        top = merged[:, -10:].copy()
    if not np.allclose(se, means + fluct, rtol=1e-10, atol=1e-12):
        raise ValueError("Binormal error decomposition failed")
    corr = tuple(float(c / d) if d > 0 else None for c, d in zip(xy, np.sqrt(xx * yy), strict=True))
    share = np.divide(top.sum(1), se, out=np.zeros_like(se), where=se > 0)
    return Scores(
        len(offsets),
        se / n,
        means / n,
        fluct / n,
        corr,
        np.sqrt(xx / n),
        np.sqrt(yy / n),
        share,
        int(switch.sum()),
        switch_se / n,
        int(transient.sum()),
        transient_se / n,
    )


def aggregate(scores):
    """Average runs equally, even when the number of eligible origins differs."""
    if not scores:
        raise ValueError("No runs")
    per_field = np.mean([s.mse for s in scores], axis=0)
    if per_field.shape != (len(FIELDS),) or not np.isfinite(per_field).all():
        raise ValueError("Invalid score")

    def by_field(attribute):
        values = np.mean([getattr(s, attribute) for s in scores], axis=0)
        return dict(zip(FIELDS, values.tolist(), strict=True))

    correlations = {}
    for i, field in enumerate(FIELDS):
        values = [s.correlation[i] for s in scores]
        # An undefined correlation is not a zero and must not drop a run.
        correlations[field] = None if None in values else float(np.mean(values))
    return {
        "mse": float(per_field.mean()),
        "fields": dict(zip(FIELDS, per_field.tolist(), strict=True)),
        "mean_mse_fields": by_field("mean_mse"),
        "fluctuation_mse_fields": by_field("fluctuation_mse"),
        "fluctuation_correlations": correlations,
        "forecast_fluctuation_rms": by_field("pred_rms"),
        "target_fluctuation_rms": by_field("truth_rms"),
        "runs": len(scores),
        "targets": sum(s.targets for s in scores),
        "switch_mse_contribution": float(np.mean([s.switch_contribution for s in scores])),
        "transient_mse_contribution": float(np.mean([s.transient_contribution for s in scores])),
    }


def mean_only_diagnostic(persistence_scores):
    """What if we copy only the last binormal mean and set fluctuations to zero?

    The two terms are orthogonal *within* a run. Square each run's target RMS
    before averaging. This diagnostic is not a forecast success criterion.
    """
    fields = np.mean([s.mean_mse + s.truth_rms**2 for s in persistence_scores], axis=0)
    return {
        "mse": float(fields.mean()),
        "fields": dict(zip(FIELDS, fields.tolist(), strict=True)),
    }


def evaluate(runs, panel, scales, predict=None, *, batch=8):
    require_scales(runs, panel, scales)
    scores = [score_run(r, scales, predict, batch=batch) for r in runs]
    groups = {r.case.group for r in runs}
    summary = aggregate(scores)
    if predict is None:
        summary["last_binormal_mean_only"] = mean_only_diagnostic(scores)
    summary["groups"] = {
        g: aggregate([s for r, s in zip(runs, scores, strict=True) if r.case.group == g])
        for g in sorted(groups)
    }
    return summary, scores
