"""E3-1 only. Verify frozen inputs and emit aggregate train32 calibration, never predictions."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from e0 import floor, reference

from forecast import data
from forecast.exports import PIN, SPLIT, cohort, digest
from forecast.panels import SCALE_PIN

from . import diagnostics, inputs, rules, runner

ROOT = SPLIT.parent
FREEZE = ROOT / "results/E3/setup.json"
RULES_PIN = "37bfdc86b80c5d8b29e327b5fb11c684bfd944fec469fafa0d5bde7580d0849b"


def contract():
    paths = [
        *(f"e0/{k}.py" for k in ("floor", "reference", "moment9", "physics", "review")),
        *(
            f"e1/forecast/{k}.py"
            for k in (
                "data",
                "exports",
                "stats",
                "model",
                "comparison",
                "mixers",
                "big",
                "training",
                "panels",
            )
        ),
        *(
            f"e1/freerun/{k}.py"
            for k in ("inputs", "runner", "diagnostics", "rules", "score", "setup")
        ),
        "e1/uv.lock",
        "results/E1/reference.json",
        "results/E2/losses.csv",
        "results/E2d/double/losses.csv",
        "results/E2d/big/losses.csv",
    ]
    return {
        "task": "E3-1-setup",
        "manifest": inputs.PANEL_PIN,
        "split": PIN,
        "scales": SCALE_PIN,
        "sources": {path: digest(ROOT / path) for path in paths},
        "steps": inputs.STEPS,
        "history": inputs.HISTORY,
        "support_history": inputs.SUPPORT,
        "dtype": "float32",
        "stop_rms": runner.RMS_STOP,
        "leads_us": list(diagnostics.LEADS_US),
        "validity_order": list(reference.POSITIVE),
        "grid_margin": rules.GRID_MARGIN,
        "near_zero": rules.NEAR_ZERO,
        "flux": list(rules.FLUX),
        "weighting": "equal runs, radii, species and flux types",
    }


def frozen():
    obj = json.loads(FREEZE.read_bytes())
    payload = json.dumps(obj["rules"], sort_keys=True, allow_nan=False).encode()
    if (
        obj["contract"] != contract()
        or digest(inputs.SCALE_FILE) != SCALE_PIN
        or digest(inputs.MANIFEST) != inputs.PANEL_PIN
        or hashlib.sha256(payload).hexdigest() != RULES_PIN
    ):
        raise ValueError("E3 contract drift; review before scoring")
    return obj["rules"]


def check_pilot(root, panel, calibration):
    """Independent reconstruction from the eight already staged training volumes."""

    def check_metrics(actual, expected):
        for key, value in expected.items():
            if isinstance(value, dict):
                check_metrics(actual[key], value)
            elif value is None or isinstance(value, bool):
                if actual[key] != value:
                    raise ValueError("Changed support or quality flag")
            else:
                np.testing.assert_allclose(actual[key], value, rtol=1e-10, atol=0)

    for case in cohort("pilot"):
        run = data.load(root, case)
        if run.marker_sha256 != panel.scales.markers[cohort("train32").index(case)]:
            raise ValueError("Unmatched pilot")
        cut = floor.moment_run(panel.training[case.sid])
        with np.load(root / case.prefix / "core/geometry.npz", allow_pickle=False) as g:
            a, b = [diagnostics.plane(x, g) for x in np.split(run.fields[-2 * inputs.STEPS :], 2)]
        for k in a:
            actual = a[k] if k in ("weight", "dy_m", "x_m") else np.concatenate((a[k], b[k]))
            # The Cholesky basis can round differently across BLAS implementations.
            if k == "velocity":
                np.testing.assert_allclose(actual, cut[k], rtol=0, atol=1e-12 * abs(cut[k]).max())
            else:
                np.testing.assert_array_equal(actual, cut[k])
        test = diagnostics.compare(a, b, calibration["thresholds"])
        ref = floor.pair(cut, calibration["thresholds"])
        check_metrics(test, ref)


def audit(receipts, weights, pilot):
    torch.set_num_threads(2)
    panel = inputs.prepare(receipts)
    entries = inputs.endpoints()
    for name in entries:
        inputs.restore(weights, name, panel)
    calibration = rules.calibrate(panel.training)
    check_pilot(pilot, panel, calibration)
    return {
        "contract": contract(),
        "inputs": {
            "checkpoints": len(entries),
            "checkpoint_bytes": sum(v["bytes"] for v in entries.values()),
            "training": len(panel.training),
            "validation": len(panel.validation),
            "pilot_windows": 2 * len(cohort("pilot")),
        },
        "rules": calibration,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("receipts", "weights", "pilot"):
        parser.add_argument(name, type=Path)
    result = audit(**vars(parser.parse_args()))
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
