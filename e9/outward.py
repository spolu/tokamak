"""E9 reverse-direction test: forecast later outer fluctuations using earlier separatrix data."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from forecast.exports import cohort, digest
from freerun import inputs, setup

from e0 import moment9

from . import paired
from .dataset import CENTER, LABELS, ORIGINS, PAST, ROSTER, TRAIN, guard, load, mean
from .delay import LAGS
from .score import write

PANEL = "288883f2ea6f7b1d6814fc63068c55fdf705ab8d20115bd3c87d3f201bf0b6db"
MORE = tuple(c for c in cohort("train32") if c not in ROSTER)
RINGS = (16, 19, 26)
FIELDS = ("ni_rms", "v_rms")
VIEWS = ("A", "B", "C", "D", "OldG", "Rho")
PAIRS = (("A", "B"), ("A", "C"), ("B", "C"), ("D", "C"), ("OldG", "C"), ("B", "Rho"), ("Rho", "C"))


def native(path):
    """Use stored E0 drifts to construct x=12 and x=26 independently of the E9 cache."""
    with np.load(path, allow_pickle=False) as rec:
        if list(rec["ix"]) != [5, 12, 26] or int(rec["iz"]) != 8:
            raise ValueError("Wrong cuts")
        w = rec["weight"]
        v = rec["exb_x"].astype(float)
        d = moment9.diagnostics(rec["moment9"], v, rec["grad_b_x"])
        levels = [d[k] for k in ("ne", "ni", "Te", "Ti")]
        fluctuations = [x - mean(x, w)[..., None] for x in (*levels, d["phi"], v)]
        result = [mean(x, w) for x in levels] + [np.sqrt(mean(x * x, w)) for x in fluctuations]
        result.append(mean(fluctuations[1] * fluctuations[-1], w) / 1e20)
        return np.stack(result, axis=-1)[:, 1:]


def records(root, cache):
    setup.frozen()
    base = root / "h1/receipts"
    inputs.prepare(base)
    data, info = load(cache)
    if info["panel"] != PANEL or len(MORE) != 24:
        raise ValueError("Changed panel")
    old = data["rings"][..., [*range(10), LABELS.index("turbulent")]]
    extra = np.stack([native(base / r.prefix / "reference.npz") for r in (*ROSTER, *MORE)])
    np.testing.assert_allclose(extra[: len(ROSTER)], old[:, :, [CENTER, 25]], rtol=3e-8, atol=1e-8)
    for cell in RINGS:
        if cell == 26:
            yield cell, (*ROSTER, *MORE), extra[:, :, 0], extra[:, :, 1]
        else:
            yield cell, ROSTER, old[:, :, CENTER], old[:, :, cell - 1]


def derived(a):
    product = a[..., 5] * a[..., 9] / 1e20
    if np.any(product <= 0):
        raise ValueError("No fluctuation support")
    return np.concatenate([a, product[..., None], (a[..., -1] / product)[..., None]], axis=-1)


def prepare(cell, roster, source, outer):
    loc, sep = map(derived, (outer, source))
    local = paired.history(loc)
    mean100 = paired.history(loc, 50).mean(axis=2)
    base = paired.standard(
        np.concatenate([local, paired.repeated(mean100), paired.controls(roster)], axis=-1)
    )
    current = paired.standard(paired.history(sep[..., 4:]))
    stale = paired.standard(paired.history(sep[..., 4:], delay=40))
    # Within each standardized source slot: six RMS, G, H, rho.
    y = np.stack([outer[:, ORIGINS + LAGS[k][cell] // 2, LABELS.index(k)] for k in FIELDS], axis=-1)
    cols = [LABELS.index(k) for k in FIELDS]
    baselines = {
        "pilot": np.broadcast_to(y[:TRAIN].mean((0, 1)), y.shape),
        "persist": local[:, :, -1, cols],
        "mean100": mean100[..., cols],
    }
    return base, current, stale, y, baselines


def view(base, current, stale, name):
    if name not in VIEWS:
        raise ValueError("Unknown view")
    added = np.zeros((*base.shape[:3], 8))
    if name != "A":
        src = stale if name == "D" else current
        added[..., :7] = src[..., [0, 1, 2, 3, 4, 5, 7]]
        if name not in ("A", "B"):
            added[..., 7] = (stale if name == "OldG" else src)[..., 8 if name == "Rho" else 6]
    return np.concatenate([base, added], axis=-1)


def tables(cell, roster, target, forecasts, split):
    scores, contrasts, by_run = [], [], []
    cut = slice(TRAIN, len(ROSTER)) if split == "validation" else slice(len(ROSTER), None)
    cases = roster[cut]
    for j, key in enumerate(FIELDS):
        label = {"cell": cell, "field": key, "lead_us": LAGS[key][cell], "runs": len(cases)}
        y = target[cut, :, j]
        train = target[:TRAIN, :, j]
        for (model, name), p in forecasts.items():
            v = p[:, cut, :, j]
            head = {**label, "model": model, "view": name}
            scores.append({**head, **paired.score(y, v, train)})
            raw, within = paired.error(y, v)
            for i, c in enumerate(cases):
                by_run.append({**head, "run": c.sid, "mse": raw[i], "centered_mse": within[i]})
        for model in ("ridge", "transformer"):
            for a, b in PAIRS:
                left, right = [forecasts[model, k][:, cut, :, j] for k in (a, b)]
                contrasts.append(
                    {
                        **label,
                        "model": model,
                        "base": a,
                        "added": b,
                        **paired.compare(y, left, right, cases),
                    }
                )
    return scores, contrasts, by_run


def run(root, cache, out):
    torch.set_num_threads(1)

    def check():
        guard(root, out)
        guard(cache, Path("results/E9/outward"))

    check()
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    table = out / "tables"
    table.mkdir()
    results = {k: ([], [], []) for k in ("validation", "other_train")}
    files = {}
    for cell, roster, source, outer in records(root, cache):
        base, current, stale, target, controls = prepare(cell, roster, source, outer)
        pred = {("control", k): v[None] for k, v in controls.items()}
        for name in VIEWS:
            x = view(base, current, stale, name)
            for model, p in paired.fit(x, target, PAST * base.shape[-1], check):
                pred[model, name] = p
            print(cell, name, "complete", flush=True)
        path = out / f"{cell}.npz"
        with path.open("xb") as f:
            np.savez(f, target=target, **{f"{k}_{v}": p for (k, v), p in pred.items()})
        files[path.name] = digest(path)
        for panel, groups in results.items():
            if cell != 26 and panel != "validation":
                continue
            for dest, part in zip(groups, tables(cell, roster, target, pred, panel), strict=True):
                dest.extend(part)
    check()
    for panel, groups in results.items():
        for k, rows in zip(("scores", "contrasts", "runs"), groups, strict=True):
            write(table / f"{panel}-{k}.csv", rows)
    with (out / "done.json").open("x") as f:
        json.dump({"panel": PANEL, "files": files}, f, allow_nan=False)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("cache", type=Path)
    cli.add_argument("out", type=Path)
    run(**vars(cli.parse_args()))
