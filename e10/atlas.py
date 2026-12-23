"""Reduce private XL probes to run-balanced, public response statistics. No model execution."""

import argparse
import json
from pathlib import Path

import numpy as np
from forecast.exports import cohort, digest
from freerun.inputs import endpoints

from .check_law import DC, ISO, NET, C
from .intervene import STEP, T
from .transport import NAME
from .xl import NULLS, ORIGINS

NAMES = ("P", "X", "Q", "iso", "P_fixed", "X_fixed")


def load(path, group, edits=False):
    info = json.loads((path / "done.json").read_bytes())
    names = [c.sid for c in cohort(group)]
    if edits:
        files = [f"{n}.json" for n in names]
    else:
        files = [f"{n}-{t}.npz" for n in names for t in ORIGINS[group]]
    if info["checkpoint"] != [NAME, endpoints()[NAME]["sha256"]] or set(files) != set(
        info["files"]
    ):
        raise ValueError("Wrong checkpoint or coverage")
    rows = []
    for key in files:
        p = path / key
        if digest(p) != info["files"][key]:
            raise ValueError("Changed observations")
        if edits:
            rows.append(json.loads(p.read_bytes()))
        else:
            with np.load(p, allow_pickle=False) as z:
                if tuple(z["names"]) != NAMES:
                    raise ValueError("Readout order changed")
                rows.append({k: z[k] for k in ("spectral", "temporal", "level")})
    result = {k: np.stack([r[k] for r in rows]) for k in rows[0]}
    if not all(np.isfinite(v).all() for v in result.values()):
        raise ValueError("Nonfinite intervention")
    if not edits:
        result = {k: v.reshape(len(names), 4, *v.shape[1:]) for k, v in result.items()}
        if result["spectral"].shape[2:] != (6, 1 + NULLS, 6, 7) or result["temporal"].shape[2:] != (
            6,
            6,
            17,
        ):
            raise ValueError("Unexpected layer count")
    return info, result


def relation(x, y):
    """Origin and gate axes pooled within each run; slope through zero, no centering."""
    x, y = [z.reshape(len(z), -1) for z in (x, y)]
    xy = (x * y).sum(1)
    xx, yy = ((z * z).sum(1) for z in (x, y))
    if np.any(xx * yy <= 0):
        raise ValueError("Undefined slope or cosine")
    slopes, cosines = xy / xx, xy / np.sqrt(xx * yy)
    return {
        "slope": float(np.median(slopes)),
        "cosine": float(np.median(cosines)),
        "slopes": slopes.tolist(),
        "cosines": cosines.tolist(),
    }


def relations(x, *, split=True):
    p, g, q, iso, pf, gf = np.moveaxis(x, 2, 0)
    result = {"P": relation(g, p), "Q": relation(g, q), "iso": relation(iso, p)}
    if split:
        result["fixed_v"] = relation(gf, pf)
        result["velocity_only"] = relation(g - gf, p - pf)
    return result


def response(d):
    spectral, temporal = d["spectral"], d["temporal"]
    actual = spectral[:, :, :, 0]
    result = {
        "level": relations(d["level"], split=False),
        "all": relations(actual),
        "wave": relations(actual[..., 1:]),
        "dc": relations(actual[..., 0]),
        "heads": relations(temporal),
        "temporal_rms": np.sqrt(np.mean(temporal**2, axis=(0, 1))).tolist(),
        "spectral_rms": np.sqrt(np.mean(actual**2, axis=(0, 1))).tolist(),
        "null_rms": np.sqrt(np.mean(spectral[:, :, :, 1:] ** 2, axis=(0, 1))).tolist(),
    }
    controls = [relations(spectral[:, :, :, i, :, 1:]) for i in range(1, NULLS + 1)]
    result["rotations"] = {
        k: {key: [c[k][key] for c in controls] for key in ("slope", "cosine")}
        for k in ("P", "fixed_v", "velocity_only")
    }
    return result


def rms(x):
    return np.sqrt(np.mean(x**2, axis=0))


def summary(y):
    p, x = y[:, :2].T
    return {
        "rms": rms(y).tolist(),
        "slope": float(x @ p / (x @ x)),
        "cosine": float((x @ p) / (np.linalg.norm(x) * np.linalg.norm(p))),
        "rule_residual_rms": float(rms(p - C * x)),
        "same_sign": int((p * x > 0).sum()),
    }


def interventions(d, e):
    def difference(name):
        return (e[name + "_1"] - e[name + "_-1"]) / 2

    j = ORIGINS["validation"].index(T)
    np.testing.assert_allclose(e["intact"][:, :3], d["level"][:, j, :3], atol=2e-4, rtol=2e-5)
    checks = {}
    for k in (0, 3):
        for i in (0, 1):
            key = f"bin{k}_{i}"
            checks[key] = (difference(key), d["spectral"][:, j, :3, i, 0, k])
    checks["head"] = ((e[f"head_{STEP}"] - e[f"head_{-STEP}"]) / 2, d["temporal"][:, j, :3, 1, 8])
    finite = {}
    for key, (obs, pred) in checks.items():
        finite[key] = summary(obs) | {
            "relative_rms": (rms(obs[:, :3] / STEP - pred) / rms(pred)).tolist()
        }
    cuts = np.stack([e[f"cut_{i}"] for i in range(17)], axis=1)
    both = np.concatenate([e["intact"][:, None], cuts], axis=1)
    err = abs(both - e["truth"][:, None])
    thermal = {
        k[:-2]: summary(difference(k[:-2]))
        for k in e
        if k.startswith(("gap", "mixed")) and k.endswith("_1")
    }
    return {
        "step": STEP,
        "finite": finite,
        "thermal": thermal,
        "ablation": {
            "changes": [summary(x - e["intact"]) for x in cuts.swapaxes(0, 1)],
            "errors": err.mean(0).tolist(),
            "worse": (err > err[:, :1]).sum(0).tolist(),
        },
    }


def main(root, dest):
    pilot, train = load(root / "pilot", "pilot")
    valid, check = load(root / "validation", "validation")
    _, edits = load(root / "edits", "validation", edits=True)
    if pilot["weights"] != valid["weights"]:
        raise ValueError("Weight audit differs")
    obs = response(train)
    coefficients = [obs["wave"][k]["slope"] for k in ("P", "iso", "Q")] + [obs["dc"]["P"]["slope"]]
    if [round(z, 4) for z in coefficients] != [C, ISO, NET, DC]:
        raise ValueError("Pilot did not reproduce frozen rule")
    result = {
        "checkpoint": NAME,
        "order": list(NAMES),
        "runs": {k: [r.sid for r in cohort(k)] for k in ORIGINS},
        "weights": pilot["weights"],
        "pilot": obs,
        "validation": response(check),
        "interventions": interventions(check, edits),
    }
    with dest.open("x") as f:
        json.dump(result, f, allow_nan=False, sort_keys=True, indent=2)
        f.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("dest", type=Path)
    main(**vars(parser.parse_args()))
