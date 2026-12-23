"""E10: causal tests of spectral alignment vs amplitudes, history, shear and anisotropy."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from forecast.exports import digest

from e9 import paired
from e9.dataset import PAST, ROSTER, TRAIN
from e9.score import write

from .alignment import CASES, GROUPS, HORIZONS, OUTPUTS, check, restore

SPECTRAL = ("Spectra", "Signed", "Phase", "OldQ", "Voltage", "InPhase")
VIEWS = ("Base", "NoShape", "NoPower", "Shear", "Gap", "Both", "History", *SPECTRAL)
CONTRASTS = (
    ("NoShape", "Base"),
    ("NoPower", "Base"),
    ("Base", "Shear"),
    ("Base", "Gap"),
    ("Base", "Both"),
    ("Both", "History"),
    ("History", "Spectra"),
    ("Spectra", "Signed"),
    ("Signed", "Phase"),
    ("OldQ", "Phase"),
    ("Spectra", "Voltage"),
    ("Spectra", "InPhase"),
    ("InPhase", "Voltage"),
)


def features(d, reduced=False):
    n = len(CASES) if reduced else len(ROSTER)

    def seen(k, lag=0):
        x = d[k][:n]
        if x.ndim == 2:
            x = x[..., None]
        return paired.standard(paired.history(x, delay=lag))

    slots = {"local": seen("local"), "H": seen("H")}
    static = paired.standard(paired.controls(CASES[:n]))
    slots.update(delta=static[..., :1], power=static[..., 1:])
    if not reduced:
        slots.update(grad=seen("grad"), gap=seen("gaps"), shear=seen("shear"))
    slots.update(
        G=seen("G"),
        rho=seen("rho"),
        spectra=seen("spectra"),
        c=seen("c"),
        q=seen("q"),
        voltage_c=seen("voltage_c"),
        voltage_q=seen("voltage_q"),
    )
    return slots, seen("q", 40)


def view(slots, old, name):
    if name not in VIEWS:
        raise ValueError("Unknown view")
    keys = {"local", "H", "grad", "delta", "power"}
    if name == "NoShape":
        keys.remove("delta")
    if name == "NoPower":
        keys.remove("power")
    if name in ("Shear", "Both", "History", *SPECTRAL):
        keys.add("shear")
    if name in ("Gap", "Both", "History", *SPECTRAL):
        keys.add("gap")
    if name in ("History", *SPECTRAL):
        keys.update(("G", "rho"))
    if name in SPECTRAL:
        keys.add("spectra")
    if name in ("Signed", "Phase", "OldQ"):
        keys.add("c")
    if name in ("Phase", "OldQ"):
        keys.add("q")
    if name in ("Voltage", "InPhase"):
        keys.add("voltage_c")
    if name == "Voltage":
        keys.add("voltage_q")
    data = []
    for k, z in slots.items():
        if k not in keys:
            z = np.zeros_like(z)
        elif k == "q" and name == "OldQ":
            z = old
        data.append(z)
    return np.concatenate(data, axis=-1)


def factor(pred):
    return pred[..., 0] * pred[..., 1] * pred[..., 2] / 1e20


def tables(pred, y, group):
    split = GROUPS[group]
    roster = CASES[split]
    scores, contrasts, cases = [], [], []
    for j, h in enumerate(HORIZONS):
        for k, output in enumerate(OUTPUTS):
            labels = y[split, :, j, k]
            train = y[:TRAIN, :, j, k]
            header = {"lead_us": h * 2, "target": output, "runs": len(roster)}
            for (method, name), p in pred.items():
                paths = {"direct": p[:, split, :, j, k]}
                if output == "G" and method != "control":
                    paths["product"] = factor(p[:, split, :, j])
                    contrasts.append(
                        {
                            **header,
                            "method": method,
                            "base": name,
                            "added": name + "_product",
                            **paired.compare(labels, paths["direct"], paths["product"], roster),
                        }
                    )
                for path, values in paths.items():
                    key = {**header, "method": method, "view": name, "path": path}
                    scores.append(
                        {
                            **key,
                            **paired.score(labels, values, train),
                            "negative_predictions": int((values < 0).sum()),
                            "rho_outside": int((abs(values) > 1).sum()) if k == 2 else None,
                        }
                    )
                    if output in ("rho", "G"):
                        mse, center = paired.error(labels, values)
                        for i, c in enumerate(roster):
                            cases.append(
                                {**key, "run": c.sid, "mse": mse[i], "centered_mse": center[i]}
                            )
            for a, b in CONTRASTS:
                for method in ("ridge", "transformer"):
                    if (method, a) not in pred or (method, b) not in pred:
                        continue
                    left, right = [pred[method, s][:, split, :, j, k] for s in (a, b)]
                    contrasts.append(
                        {
                            **header,
                            "method": method,
                            "base": a,
                            "added": b,
                            **paired.compare(labels, left, right, roster),
                        }
                    )
    return scores, contrasts, cases


def run(root, out):
    torch.set_num_threads(1)
    check(root, out)
    d = restore(root)
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    hashes = {}
    for reduced in (False, True):
        n = len(CASES) if reduced else len(ROSTER)
        target = d["target"][:n]
        slots, old = features(d, reduced)
        x0 = view(slots, old, "Base")
        columns = int(np.any(x0[:TRAIN] != 0, axis=(0, 1, 2)).sum()) * PAST
        pred = {
            ("control", "persist"): d["persist"][None, :n],
            ("control", "mean100"): np.broadcast_to(d["trailing"][None, :n], target[None].shape),
            ("control", "pilot"): np.broadcast_to(target[:TRAIN].mean((0, 1)), target[None].shape),
        }
        views = ("History", *SPECTRAL) if reduced else VIEWS
        for name in views:
            x = view(slots, old, name)
            for method, p in paired.fit(
                x, target, columns, lambda: check(root, out), seeds=() if reduced else paired.SEEDS
            ):
                pred[method, name] = p
            print("reduced" if reduced else "full", name, "done", flush=True)
        path = out / ("reduced.npz" if reduced else "full.npz")
        with path.open("xb") as f:
            np.savez(f, **{f"{k}_{v}": p for (k, v), p in pred.items()})
        hashes[path.name] = digest(path)
        for group in ("validation", "other_train") if reduced else ("validation",):
            tag = "validation_short" if reduced and group == "validation" else group
            for label, items in zip(
                ("scores", "contrasts", "runs"), tables(pred, target, group), strict=True
            ):
                write(root / "tables" / f"{tag}-{label}.csv", items)
    with (out / "done.json").open("x") as f:
        json.dump({"files": hashes, "data": digest(root / "values.npz")}, f)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("out", type=Path)
    run(**vars(cli.parse_args()))
