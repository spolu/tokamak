"""E10: publish run-balanced summaries only. No individual states, heads' vectors or fits."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from forecast import data

from . import c8
from . import c8_heads as hd
from . import c8_kinetic as kn
from . import c8_report as previous
from . import c8_subspace as sub
from . import c8_transfer as tr
from .c8 import require

LABELED = np.array([c in hd.KINETIC for c in hd.cases("heads")])
PANELS = {"1MW": LABELED, "other": ~LABELED, "all": np.ones(len(LABELED), dtype=bool)}


def describe(values):
    return previous.describe(values, 0)


def dump(folder, name, rows):
    require(rows and all(tuple(r) == tuple(rows[0]) for r in rows), "Inconsistent columns")
    with (folder / f"{name}.csv").open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            require(
                all(isinstance(x, str) or np.isfinite(x) for x in row.values()), "Nonfinite table"
            )
            writer.writerow({k: f"{v:.12g}" if isinstance(v, float) else v for k, v in row.items()})


def panel(folder):
    rows = [r for _, _, r in hd.records(folder, "heads", c8.ORIGINS)]
    return {
        k: np.stack([r[k] for r in rows if k in r]).reshape(len(LABELED), -1, *a.shape)
        for k, a in rows[1].items()
    }


def joint(a):
    return np.concatenate([a, a.mean(axis=-1, keepdims=True)], axis=-1)


def interventions(folder):
    raw = panel(folder / "heads")
    _, prior = previous.load(folder.parent / "validation", "validation")
    np.testing.assert_allclose(raw["mse"], prior["mse_full"], rtol=2e-4)
    for i, block in enumerate((2, 3)):
        np.testing.assert_allclose(
            raw["edited"][:, :, 34 + i], prior[f"mse_block_{block}"], rtol=2e-4
        )
    require(raw["replay"].shape == (16, 1) and raw["replay"].max() < 5e-5, "Warm replay")
    base, edited = joint(raw["mse"].mean(1)), joint(raw["edited"].mean(1))
    excess = edited / base[:, None] - 1
    weight = raw["attention"].mean((0, 1))
    np.testing.assert_allclose(weight.sum(-1), 1.0, atol=1e-12)
    rows = []
    for i, name in enumerate(hd.NAMES):
        ratio = excess[:, i]
        rows.append(
            {
                "head": name,
                **describe(ratio[:, -1]),
                **{field: np.median(ratio[:, j]) for j, field in enumerate(data.FIELDS)},
                **{f"lag_{j * 2}us": v for j, v in enumerate(weight[i])},
            }
        )
    checks = {
        "max_attention_error": float(raw["error"].max()),
        "max_replay_rms": float(raw["replay"].max()),
        "blocks": {str(i + 2): describe(excess[:, i + 34, -1]) for i in range(2)},
        "intact_mse": float(base[:, -1].mean()),
    }
    return rows, checks, raw


def readouts(folder, chosen):
    with np.load(folder / "validation.npz", allow_pickle=False) as rec:
        a = dict(rec)
    rows, screen = [], []
    for k, name in enumerate(kn.LABELS):
        for base in kn.VIEWS:
            intact = a[base][:, k]
            added = a[base + "_D"][:, k]
            gain = 1 - added / intact
            shifted = a[base + "_shift"][:, k]
            power = a["power"][:, k]
            rows.append(
                {
                    "label": name,
                    "base": base,
                    "skill_base": np.median(1 - intact / power),
                    "skill_with_heads": np.median(1 - added / power),
                    **describe(gain),
                    "lower_kappa": np.mean(gain[:2]),
                    "higher_kappa": np.mean(gain[2:]),
                    "shift_gain": np.median(1 - shifted / intact),
                    "beats_shift": int((added < shifted).sum()),
                }
            )
        for h, candidate in enumerate(hd.NAMES):
            extra = 1 - a["head"][:, h, k] / a["X"][:, k]
            cv = chosen["cv"][:, h, k] if k < 4 else None
            screen.append(
                {
                    "label": name,
                    "head": candidate,
                    **describe(extra),
                    "pilot_cv_median": np.median(cv) if cv is not None else "",
                    "pilot_cv_above": int((cv > 0).sum()) if cv is not None else "",
                }
            )
    return rows, screen, a


def edits(folder, raw, h, k):
    meta = json.loads((folder / "done.json").read_bytes())
    require(
        (meta["h"], meta["k"], meta["seed"], meta["controls"]) == (h, k, sub.SEED, sub.CONTROLS),
        "Wrong edit",
    )
    rec = panel(folder)
    np.testing.assert_allclose(rec["mse"][:, :, 0], raw["mse"], rtol=2e-4)
    a = joint(rec["mse"].mean(axis=1))
    gated = joint(raw["edited"][:, :, h].mean(1))
    size = rec["moved"].sum(1) / rec["total"].sum(1)
    rows = []
    for group, mask in PANELS.items():
        ratios = a[mask] / a[mask, :1] - 1
        head = gated[mask] / a[mask, 0] - 1
        for i, field in enumerate((*data.FIELDS, "all")):
            cut = ratios[:, 1, i]
            controls = ratios[:, 2:, i]
            typical = np.median(controls, axis=1)
            rows.append(
                {
                    "label": kn.LABELS[k],
                    "head": hd.NAMES[h],
                    "panel": group,
                    "n": int(mask.sum()),
                    "field": field,
                    **describe(cut),
                    "rotated": np.median(typical),
                    "paired_excess": np.median(cut - typical),
                    "above_typical": int((cut > typical).sum()),
                    "above_all": int((cut > controls.max(1)).sum()),
                    "whole_head": np.median(head[:, i]),
                    "energy_fraction": np.median(size[mask]),
                }
            )
    return rows, rec


def transfer(decoding):
    results = []
    scores = dict(zip(tr.SCORES, decoding.sum(1).transpose(1, 0, 2), strict=True))
    ids = {i: hd.NAMES[h] for h, i in tr.CANDIDATES}
    np.testing.assert_allclose(scores["cut"][:, 0], scores["X"][:, 0], rtol=1e-9)
    for panel_name in ("1MW", "other"):
        mask = PANELS[panel_name]
        power, x, base, full, rotated, single, _ = [scores[n][mask] for n in tr.SCORES]
        for i, field in enumerate(data.FIELDS):
            added = 1 - full[:, i] / base[:, i]
            example = 1 - single[:, i] / x[:, i]
            results.append(
                {
                    "panel": panel_name,
                    "n": int(mask.sum()),
                    "field": field,
                    "skill_HS": np.median(1 - base[:, i] / power[:, i]),
                    "skill_with_heads": np.median(1 - full[:, i] / power[:, i]),
                    **describe(added),
                    "shift_gain": np.median(1 - rotated[:, i] / base[:, i]),
                    "beats_shift": int((full[:, i] < rotated[:, i]).sum()),
                    "candidate": ids.get(i, ""),
                    "single_gain_vs_X": np.median(example) if i in ids else "",
                    "single_wins_vs_X": int((example > 0).sum()) if i in ids else "",
                }
            )
    return results


def summarize(folder):
    info = kn.choice(folder / "fit")
    h, k = int(info["h"]), int(info["k"])
    head_rows, audit, raw = interventions(folder)
    decoding, screen, scores = readouts(folder, info)
    central, cut = edits(folder / "erasure", raw, h, k)
    visible, density = edits(
        folder / "density", raw, tr.DENSITY, kn.LABELS.index("next_2us_elc_M0")
    )
    with np.load(folder / "erasure/label.npz", allow_pickle=False) as r:
        require((int(r["h"]), int(r["k"])) == (h, k), "Wrong label")
        skill = r["skill"].sum(1)
    np.testing.assert_allclose(skill[:, 0], scores["head"][:, h, k], rtol=1e-9)
    np.testing.assert_allclose(skill[:, 1], scores["X"][:, k], rtol=1e-9)
    np.testing.assert_allclose(skill[:, 2:] / skill[:, :1], 1, rtol=1e-9)
    selected = {
        "head": hd.NAMES[h],
        "label": kn.PRIMARY[k],
        "pilot_gain": describe(info["cv"][:, h, k]),
        "gain": describe(1 - skill[:, 0] / skill[:, 1]),
        "max_readout_control_error": float(np.abs(skill[:, 2:] / skill[:, :1] - 1).max()),
    }
    results = {
        "checkpoint": c8.CHECKPOINT,
        "validation_runs": len(LABELED),
        "kinetic_runs": len(hd.KINETIC),
        "origins": c8.ORIGINS,
        "kinetic_origins": hd.POSITIONS,
        "pilot_runs": len(info["cv"]),
        "nonpositive_density": {
            "pilot": int(info["invalid"].sum()),
            "labeled": int(scores["invalid"].sum()),
        },
        "penalty": kn.RIDGE,
        "selected": selected,
        **audit,
        "max_norm_mismatch": float(max(r["mismatch"].max() for r in (cut, density))),
    }
    tables = {
        "heads": head_rows,
        "decoding": decoding,
        "readouts": screen,
        "directions": central + visible,
        "transfer": transfer(density["decoding"]),
    }
    return results, tables


def main(folder, out):
    results, tables = summarize(folder)
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in tables.items():
        dump(out, name, rows)
    with (out / "summary.json").open("x") as f:
        json.dump(results, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("folder", "out"):
        parser.add_argument(name, type=Path)
    main(**vars(parser.parse_args()))
