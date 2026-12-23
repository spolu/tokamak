"""Aggregate-only XL response atlas. Discard history-specific gradients from the report."""

import argparse
import json
from pathlib import Path

import numpy as np
from forecast.exports import digest
from freerun.inputs import endpoints

from .align_xl import NAME, PREVIOUS, pick, read
from .alignment import check


def rms(x):
    return np.sqrt((x * x).mean(0))


def compare(x, y):
    """Signed projection of y on x, and cosine of flattened response vectors."""
    xy = np.sum(x * y)
    return {
        "slope": xy / np.sum(x * x),
        "cosine": xy / np.linalg.norm(x) / np.linalg.norm(y),
        "same_sign": np.mean(x * y > 0),
        "reference_rms": np.sqrt(np.mean(x * x)),
        "rms": np.sqrt(np.mean(y * y)),
    }


def partition(a, b):
    """Split squared norm of the sum by projection; interference can be negative."""
    z = a + b
    return {
        "first_rms": np.sqrt(np.mean(a * a)),
        "second_rms": np.sqrt(np.mean(b * b)),
        "total_rms": np.sqrt(np.mean(z * z)),
        "first_share": np.sum(z * a) / np.sum(z * z),
        "second_share": np.sum(z * b) / np.sum(z * z),
        "cosine": compare(a, b)["cosine"],
    }


def gates(values, level, pair, stopped):
    dr, dh = values[:, 0], values[:, 1]
    result = {}
    for key, x in [("rho", dr), ("H", dh)]:
        u = rms(x)
        result[key] = {
            "rank": int(1 + (u > u[pair]).sum()),
            "fraction": u[pair] ** 2 / (u * u).sum(),
            "rms_grid": u.tolist(),
        }
    result["G_via_rho_then_H"] = partition(
        level[:, 1, None, None] * dr, level[:, 0, None, None] * dh
    )
    result["rho_via_n_then_v"] = partition(stopped, dr - stopped)
    result["selected_via_n_then_v"] = partition(
        stopped[:, pair[0], pair[1]], (dr - stopped)[:, pair[0], pair[1]]
    )
    return result


def analyze(a, selected, stopped):
    level = a["level"]
    result = {
        "histories": len(level),
        "rmse": rms(level - a["truth"]).tolist(),
        "persistence": rms(a["input"] - a["truth"]).tolist(),
        "heads": gates(a["heads"], level, selected, stopped["heads"]),
        "maps": gates(a["maps"][:, :, 0], level, (0, 0), stopped["maps"]),
        "DC_rotated_rho_rms": rms(a["maps"][:, 0, 1:, 0, 0]).tolist(),
    }
    for i, name in enumerate(("potential", "moments", "common")):
        x = a["response"][:, 0, :, i]
        ref = a["observed_modes"][:, 0, i, 1]
        phase = x[:, -1, 1]
        n = stopped["response"][:, -1, i, 1]
        result[name] = {
            **compare(ref, phase),
            "phase_rms_by_k": rms(phase).tolist(),
            "amplitude_rms_by_k": rms(x[:, -1, 0]).tolist(),
            "amplitude_rms": np.sqrt(np.mean(x[:, -1, 0] ** 2)),
            "phase_rms_by_lag": np.sqrt(np.mean(x[:, :, 1] ** 2, axis=(0, 2))).tolist(),
            "rho_via_n_then_v": partition(n, phase - n),
        }
    if "edits" in a:
        i, j = selected
        fd = {}
        for key, x in [
            ("phase", a["response"][:, :, -1, 0, 1, 0]),
            ("head", a["heads"][:, :, i, j]),
        ]:
            tangent = np.column_stack([x, level[:, 1] * x[:, 0] + level[:, 0] * x[:, 1]])
            err = rms(a[key + "_fd"] - tangent) / rms(tangent)
            if np.max(err) > 0.01:
                raise ValueError(f"Central difference failed: {key}")
            fd[key] = err.tolist()
        edited = a["edits"]
        if selected == PREVIOUS:
            np.testing.assert_allclose(edited[:, j], edited[:, -1], atol=2e-6)
        full = level - a["truth"]
        cut = edited - a["truth"][:, None]
        worse = (cut**2 - full[:, None] ** 2).reshape(-1, 4, 18, 3).mean(1) > 0
        result["edits"] = {
            "relative_fd": fd,
            "rmse": rms(cut).tolist(),
            "worse_runs": worse.sum(0).tolist(),
            "change_rms": rms(edited - level[:, None]).tolist(),
        }
    return result


def main(root, dest):
    check(root, dest)
    panels = {p: read(root / p, p) for p in ("pilot", "validation")}
    selected = pick(panels["pilot"]["heads"])
    if list(selected) != json.loads((root / "validation/done.json").read_bytes())["selected"]:
        raise ValueError("Selection mismatch")
    output = {"selected_one_based": [v + 1 for v in selected], "outputs": ["rho", "H", "G"]}
    folder = root / "paths"
    info = json.loads((folder / "done.json").read_bytes())
    if info["checkpoint"] != [NAME, endpoints()[NAME]["sha256"]]:
        raise ValueError("Wrong checkpoint")
    for key, a in panels.items():
        path = folder / (key + ".npz")
        if digest(path) != info["files"][path.name]:
            raise ValueError("Wrong density-path record")
        with np.load(path, allow_pickle=False) as rec:
            np.testing.assert_allclose(rec["level"], a["level"], rtol=3e-5, atol=2e-6)
            output[key] = analyze(a, selected, dict(rec))
    with (dest / "atlas.json").open("x") as f:
        json.dump(output, f, allow_nan=False, indent=2)
        f.write("\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("dest", type=Path)
    main(**vars(cli.parse_args()))
