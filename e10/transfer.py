"""Post-hoc hybrid: use only the particle flux of the existing 100-step XL forecast."""

import argparse
import json
from pathlib import Path

import numpy as np
from forecast.exports import verify_file
from freerun import fidelity, inputs, score, setup

from .check_law import C
from .displacement import measure
from .transport import NAME, cases


def estimates(history, forecast, geo, steps):
    """Independent of B. `history` is the 100 observed frames of A ending at the origin."""
    if len(history) != 100 or len(forecast) != 100 or steps not in (10, 100):
        raise ValueError("Unmatched windows")
    a = measure(history, geo)
    last = measure(history[-steps:], geo)
    net = measure(forecast[:steps], geo)
    return {
        "A_mean": a["P"],
        "persistence": last["P"],
        "direct": net["P"],
        "gradient": a["gradient"] * net["flux"],
        "wave": C * a["gap"] * net["flux"],
    }


def main(root, out):
    setup.frozen()
    panel = inputs.prepare(root / "h1/receipts")
    scale = panel.scales.fields
    files, _, _ = fidelity.evidence(root / "free2/w01")
    rows = {10: [], 100: []}
    for run, geo in cases(root, panel, "validation"):
        key = f"{NAME}/{run.case.sid}.npz"
        path = root / "fidelity/panel" / key
        verify_file(path, {"bytes": files[key]["size"], "sha256": files[key]["sha256"]})
        with np.load(path, allow_pickle=False) as rec:
            y, failure = score.unpack(rec, run, NAME)
        if failure:
            raise ValueError("Unexpected truncated replay")
        f = y * scale.std[:, None, None, None] + scale.mean[:, None, None, None]
        for steps, samples in rows.items():
            values = estimates(run.fields[:100], f, geo, steps)
            truth = measure(run.fields[100 : 100 + steps], geo)
            samples.append({**values, "target": truth["P"]})
    output = {}
    for steps, panel_rows in rows.items():
        if len(panel_rows) != 16:
            raise ValueError("Missing cases")
        arrays = {key: np.array([r[key] for r in panel_rows]) for key in panel_rows[0]}
        err = {key: abs(v - arrays["target"]) for key, v in arrays.items() if key != "target"}
        output[str(2 * steps)] = {
            key: {
                "mae": float(x.mean()),
                "median": float(np.median(x)),
                "rmse": float(np.sqrt(np.mean(x**2))),
                "wins_vs_persistence": int((x < err["persistence"]).sum()),
                "wins_vs_direct": int((x < err["direct"]).sum()),
                "absolute_error_by_run": x.tolist(),
            }
            for key, x in err.items()
        }
    with out.open("x") as f:
        json.dump(output, f, sort_keys=True, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("out", type=Path)
    main(**vars(cli.parse_args()))
