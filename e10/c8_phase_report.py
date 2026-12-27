"""E10-C8-P: publish ratios and counts, never fields, phase maps or individual tokens."""

import argparse
import json
from pathlib import Path

import numpy as np
from forecast import data

from . import c8
from . import c8_head_report as prior
from . import c8_heads as hd
from . import c8_phase as ph
from . import c8_phase_edit as edit
from . import c8_phase_law as law
from . import c8_phase_mean as mean
from . import c8_stencil_report as report
from .c8 import require


def describe(key, x):
    require(x.shape in ((8,), (16,)) and np.isfinite(x).all(), "Missing runs")
    return {key: float(np.median(x)), key + "_lo": float(x.min()), key + "_hi": float(x.max())}


def primary(folder):
    pilot = law.read(folder, "pilot")
    speed = law.selection(pilot)
    observed = law.read(folder, "heads")
    m = json.loads((folder / "heads-scores/done.json").read_bytes())
    require(m["speed"] == speed, "Speed was not fit on pilots")
    a = observed["loss"].sum(1)
    require(np.all(a[:, :, 0] > 0), "Null baseline")
    skill = 1 - a / a[:, :, :1]
    for key, s in (("physical", 1), ("stationary", 0), ("reverse", -1)):
        np.testing.assert_array_equal(
            a[:, :, law.TESTS.index(key)], a[:, :, law.TESTS.index(f"speed_{s}")]
        )
    errors = []
    controls = []
    slopes = []
    scan = []
    tangent = observed["tangent"].sum(1)
    train = pilot["loss"].sum(1)
    train_skill = 1 - train / train[:, :, :1]
    for i, area in enumerate(ph.REGIONS):
        for j, label in enumerate(ph.LABELS):
            for k, rule in enumerate(law.RULES):
                b = skill[:, i, k, j]
                loss = a[:, i, k, j, 0]
                errors.append(
                    {
                        "region": area,
                        "signal": label,
                        "rule": rule,
                        **describe("phase", b[:, 0]),
                        **describe("equal", b[:, 1]),
                        **describe("complex", b[:, 2]),
                        "wins": int((b[:, 0] > 0).sum()),
                        "mean_cosine": np.median(1 - loss / observed["weight"].sum(1)[:, i, j]),
                    }
                )
            for s in law.SPEEDS:
                k = law.TESTS.index(f"speed_{s:g}")
                x = skill[:, i, k, j, 0]
                t = train_skill[:, i, k, j, 0]
                scan.append(
                    {
                        "region": area,
                        "signal": label,
                        "multiplier": s,
                        "pilot_mean": np.mean(t),
                        "pilot_median": np.median(t),
                        **describe("phase", x),
                        "wins": int((x > 0).sum()),
                        "beats_physical": int((x > skill[:, i, 1, j, 0]).sum()),
                    }
                )
            for k, rule in enumerate(law.DIFFERENTIAL):
                dot, power, actual = tangent[:, i, k, j].T
                slopes.append(
                    {
                        "region": area,
                        "signal": label,
                        "rule": rule,
                        **describe("cosine", dot / np.sqrt(power * actual)),
                        **describe("gain", dot / power),
                        "positive": int((dot > 0).sum()),
                    }
                )
        for rule in (*law.RULES, "pilot_speed"):
            index = law.TESTS.index(f"speed_{speed:g}" if rule == "pilot_speed" else rule)
            before = a[:, i, index, 0, 0]
            after = a[:, i, 1, 0, 0]
            controls.append(
                {
                    "region": area,
                    "compared_to": rule,
                    **describe("physical_gain", 1 - after / before),
                    "physical_wins": int((after < before).sum()),
                }
            )
    areas = []
    for i, (area, sl) in enumerate(ph.REGIONS.items()):
        cells = law.IX[sl].size * len(ph.POSITIONS) * len(hd.cases("heads"))
        steps = np.sqrt(observed["step"][:, :, i].sum((0, 1)) / cells)
        areas.append(
            {
                "region": area,
                "samples": cells,
                "rms_x": steps[0],
                "rms_y": steps[1],
                "outside_xy": int(observed["outside"][:, :, 0, i].sum()),
                "outside_xyz": int(observed["outside"][:, :, 1, i].sum()),
            }
        )
    info = {
        "checkpoint": c8.CHECKPOINT,
        "axes": ph.PILOT,
        "pilot_runs": 8,
        "validation_runs": 16,
        "positions": ph.POSITIONS,
        "pilot_speed": speed,
        "zero_phase_products": int(observed["zeros"][:, :, 0].sum()),
        "undefined_rotations": int(observed["undefined"][:, :, 0].sum()),
        "max_patch_displacement": observed["max_step"].max((0, 1)).tolist(),
    }
    return info, {
        "prediction": errors,
        "speed": scan,
        "controls": controls,
        "differential": slopes,
        "support": areas,
    }


def load(folder, name, positions):
    p = folder / name
    meta = json.loads((p / "done.json").read_bytes())
    require(meta["axes"] == ph.PILOT, "Different axes")
    rows = [row for _, _, row in hd.records(p, "heads", positions)]
    return meta, {
        k: np.stack([r[k] for r in rows]).reshape(16, len(positions), *rows[0][k].shape)
        for k in rows[0]
    }


def interventions(folder, speed):
    info = {}
    table = []
    baseline = None
    for name, rules in [("edits", edit.NAMES), ("profile-edits", ("no_rotation", *mean.PROFILE))]:
        meta, r = load(folder, name, ph.EDITS)
        require(
            tuple(meta["edits"]) == rules
            and tuple(meta["positions"]) == ph.EDITS
            and meta["speed"] == speed,
            "Wrong comparison",
        )
        scores = r["scores"].sum(1)
        reference = prior.joint(r["base"].sum(1))
        if baseline is None:
            baseline = scores[:, 0]
            powers = r["power"].sum(1)
            np.testing.assert_allclose(powers[:, :2].sum(1), powers[:, 2], rtol=1e-10)
            info = {
                **describe("rotation_fraction", powers[:, 0] / powers[:, 2]),
                "zero_tokens": int(r["zeros"].sum()),
                "direct_rms_max": float(r["direct"].max()),
                "edit_positions": ph.EDITS,
            }
        else:
            np.testing.assert_allclose(baseline, scores[:, 0], rtol=2e-4)
        head = report.recovery(scores[:, :, 0])
        output = report.recovery(prior.joint(scores[:, :, 1:10]))
        mse = prior.joint(scores[:, :, 10:])
        delta = mse / reference[:, None] - 1
        for i, rule in enumerate(rules):
            if name == "profile-edits" and not i:
                continue
            for j, field in enumerate((*data.FIELDS, "all")):
                table.append(
                    {
                        "rule": rule,
                        "field": field,
                        **describe("head", head[:, i]),
                        **describe("recovery", output[:, i, j]),
                        **describe("mse_change", delta[:, i, j]),
                        "closer": int((output[:, i, j] > 0).sum()),
                        "beats_no_rotation": int((mse[:, i, j] < mse[:, 0, j]).sum()),
                        "worse_than_intact": int((delta[:, i, j] > 0).sum()),
                        "mean_mse": np.mean(mse[:, i, j]) / len(ph.EDITS),
                        "mean_intact_mse": np.mean(reference[:, j]) / len(ph.EDITS),
                    }
                )
    return info, table


def profiles(folder):
    meta, r = load(folder, "profiles", ph.POSITIONS[1:])
    require(tuple(meta["variants"]) == mean.VARIANTS, "Different profiles")
    a = r["loss"].sum(1)
    skill = 1 - a / a[:, :, :1]
    modal = r["modal"].sum(1)
    bands = 1 - modal / modal[:, :, :1]
    profiles = []
    spectral = []
    for i, area in enumerate(ph.REGIONS):
        for j, label in enumerate(ph.LABELS):
            for k, key in enumerate(mean.VARIANTS, 1):
                x = skill[:, i, k, j, 0]
                current = skill[:, i, 1 + (k - 1) % 2, j, 0]
                profiles.append(
                    {
                        "region": area,
                        "signal": label,
                        "rule": key,
                        **describe("phase", x),
                        "wins": int((x > 0).sum()),
                        "current_wins": int((current > x).sum()),
                        "current_gain": np.median(1 - (1 - current) / (1 - x)),
                    }
                )
            for k, scale in enumerate(mean.SCALES, 1):
                for b in range(5):
                    v = bands[:, i, k, j, b]
                    spectral.append(
                        {
                            "region": area,
                            "signal": label,
                            "multiplier": scale,
                            "band": b + 1,
                            **describe("phase", v),
                            "wins": int((v > 0).sum()),
                            "loss_share": np.median(
                                modal[:, i, 0, j, b] / modal[:, i, 0, j].sum(1)
                            ),
                        }
                    )
    return profiles, spectral


def main(folder, out):
    info, tables = primary(folder)
    more, tables["edits"] = interventions(folder, info["pilot_speed"])
    info.update(more)
    tables["profiles"], tables["modes"] = profiles(folder)
    out.mkdir(parents=True, exist_ok=True)
    for key, rows in tables.items():
        prior.dump(out, key, rows)
    with (out / "summary.json").open("x") as f:
        json.dump(info, f, sort_keys=True, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("folder", "out"):
        parser.add_argument(name, type=Path)
    main(**vars(parser.parse_args()))
