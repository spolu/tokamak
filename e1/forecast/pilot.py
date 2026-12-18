"""Offline pilot acceptance. References are opened only after independent fitting and scoring."""

import argparse
import json
from pathlib import Path

import numpy as np

from .data import FIELDS, load, origins
from .exports import MARKER, PIN, REFERENCE, cohort, digest, manifest, verify_file
from .metrics import evaluate
from .stats import fit


def check_references(root, runs, scales, scores):
    sums, squares = np.zeros((2, len(FIELDS)))
    n = 0
    worst = 0.0
    for run, s in zip(runs, scores, strict=True):
        folder = root / run.case.prefix
        marker = folder / MARKER
        if digest(marker) != run.marker_sha256:
            raise ValueError("Changed marker")
        items = manifest(marker.read_bytes(), run.case, reference=True)
        verify_file(folder / REFERENCE, items[REFERENCE])
        with np.load(folder / REFERENCE, allow_pickle=False) as g:
            cells = int(np.prod(run.fields.shape[2:]))
            if (
                str(g["id"]) != run.case.sid
                or str(g["manifest"]) != PIN
                or tuple(g["moment9_fields"]) != FIELDS
                or int(g["m9_cell_count"]) != len(run.frame) * cells
                or int(g["m9_forecast_origins"]) != s.targets
                or int(g["m9_forecast_cells"]) != s.targets * cells
            ):
                raise ValueError("Reference support disagrees")
            sums += g["m9_total"]
            squares += g["m9_squares"]
            n += int(g["m9_cell_count"])
            expected = g["m9_forecast_delta_squared"] / (s.targets * cells) / scales.fields.std**2
            np.testing.assert_allclose(s.mse, expected, rtol=1e-10, atol=0)
            worst = max(worst, float(np.max(abs(s.mse - expected))))
    if scales.panel == "train32" and all(r.case.role == "select" for r in runs):
        return worst  # Validation checks increments only. Never refit transforms here.
    mean = sums / n
    std = np.sqrt(squares / n - mean**2)
    np.testing.assert_allclose((scales.fields.mean - mean) / std, 0, atol=1e-10)
    np.testing.assert_allclose(scales.fields.std, std, rtol=1e-10, atol=0)
    return worst


def pilot(root):
    runs = [load(root, c) for c in cohort("pilot")]
    scales = fit(runs, "pilot")
    summary, scores = evaluate(runs, "pilot", scales)
    worst = check_references(root, runs, scales, scores)
    frames = sum(len(r.frame) for r in runs)
    if frames != 4734 or summary["targets"] != 4670 or round(summary["mse"], 5) != 0.17249:
        raise ValueError("Pilot baseline changed")
    return summary | {
        "panel": "pilot",
        "frames": frames,
        "max_abs_reference_error": worst,
        "eligible": {h: sum(len(origins(r.frame, h)) for r in runs) for h in (1, 4, 16, 64)},
        "max_top10_share": float(np.max([s.top10_share for s in scores])),
        "revision_switches": sum(s.switches for s in scores),
        "mean_mse": float(np.mean([s.mean_mse for s in scores])),
        "fluctuation_mse": float(np.mean([s.fluctuation_mse for s in scores])),
        "switch_mse_contribution": float(np.mean([s.switch_contribution for s in scores])),
        "constant_geometry_indices": np.flatnonzero(scales.geometry.constant).tolist(),
        "constant_control_indices": np.flatnonzero(scales.controls.constant).tolist(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Local directory containing v1/train/<id>/")
    print(json.dumps(pilot(parser.parse_args().root), indent=2, allow_nan=False))
