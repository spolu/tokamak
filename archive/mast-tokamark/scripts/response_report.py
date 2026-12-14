"""Radial NBI maps and detection-conditioned timing. No shot IDs or target arrays in reports."""

import argparse
import json

import numpy as np
from radial_response import CFG, PLAN, PRIVATE, PUBLIC, SEEDS, cases

from tokop.metrics.pulses import band, outcomes
from tokop.metrics.scores import paired
from tokop.run import save_json

WIDTHS = PLAN["contrasts"]["bands_cm"]
MIN = CFG["min_shots"]


def diff(x, y, ids):
    """x and y are per-shot errors after averaging seeds."""
    if len(ids) < MIN:
        return {"n_shots": len(ids)}
    row = paired(
        dict(zip(map(str, ids), x.tolist(), strict=True)),
        dict(zip(map(str, ids), y.tolist(), strict=True)),
    )
    return {k: row[k] for k in ("n_shots", "delta", "ci95")} | {
        "model": float(x.mean()),
        "reference": float(y.mean()),
    }


def metrics(actual, pred, history, ids, sd):
    first, peak, _ = outcomes(actual, history, sd, CFG)
    observed = first >= 0
    results = {}
    timing, amplitude = {}, {}
    for name, p in pred.items():
        rep = [outcomes(trace, history, sd, CFG) for trace in p]
        crossings = np.stack([r[0] for r in rep])
        joint = observed[None] & (crossings >= 0)
        timing[name] = np.where(joint, 5.0 * abs(crossings - first), np.nan).mean(axis=0)
        by_seed = abs(np.stack([r[1] for r in rep]) - peak)
        amplitude[name] = by_seed.mean(axis=0)
        results[name] = {
            "misses_per_seed": float((observed[None] & (crossings < 0)).sum() / len(rep)),
            "false_per_seed": float((~observed[None] & (crossings >= 0)).sum() / len(rep)),
            "last_peak_per_seed": float((p.argmax(-1) == 9).sum() / len(rep)),
            "peak_mae": float(amplitude[name].mean()),
            "peak_seed_sd": float(by_seed.mean(axis=1).std(ddof=1)),
        }
    comparisons = {}
    contrasts = [(k, "local") for k in pred if k != "local"]
    contrasts.extend(("wide24", k) for k in ("stencil91", "dilated91") if k in pred)
    for a, b in contrasts:
        ok = np.isfinite(timing[a]) & np.isfinite(timing[b])
        comparisons[a + "-" + b] = {
            "arrival": diff(timing[a][ok], timing[b][ok], ids[ok]),
            "peak": diff(amplitude[a], amplitude[b], ids),
        }
    return {"observed_arrivals": int(observed.sum()), "detection": results, "contrasts": comparisons}


def scan(w, h, pred):
    table = {}
    coords = w.channel_coords[0]
    for cm in WIDTHS:
        # The shared band function includes both nominal endpoints.
        cfg = {**CFG, "test_R_m": cm / 100}
        hist = band(h, coords, cfg)
        actual = band(w.target_y[..., 0], coords, cfg)
        base = np.isfinite(hist).all(1) & (hist.std(axis=1) > 0)
        ok = base & np.isfinite(actual).all(1)
        row = table[cm] = {
            "eligible": int(ok.sum()),
            "bad_baseline": int((~base).sum()),
            "incomplete": int((base & ~ok).sum()),
            "last_peak": int((actual[ok].argmax(1) == 9).sum()),
        }
        if ok.sum() < MIN:
            continue
        forecasts = {k: band(v[:, ok], coords, cfg) for k, v in pred.items()}
        for sd in (3, 2, 4):
            row[sd] = metrics(actual[ok], forecasts, hist[ok], w.shot_id[ok], sd)
    return table


def native(y, h, pred):
    """Require a full six-frame history per cell; mask support before any average."""
    base = h.mean(1)[:, None, :]
    valid = np.isfinite(y) & np.isfinite(base)
    n = valid.sum(0)

    def average(values):
        return np.divide(
            np.where(valid, values, 0.0).sum(0),
            n,
            out=np.full_like(n, np.nan, dtype=float),
            where=n >= MIN,
        )

    truth = average(y - base)
    reference = abs(pred["local"] - y).mean(0)
    maps = {"support": n, "truth": truth}
    for model, p in pred.items():
        maps[model + "_change"] = average(p.mean(0) - base)
        maps[model + "_bias"] = average(p.mean(0) - y)
        maps[model + "_diff"] = average(abs(p - y).mean(0) - reference)
    return maps


def panels(out, maps, models):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image

    fig, ax = plt.subplots(
        len(models) + 1,
        3,
        figsize=(11, 1.58 * (1 + len(models))),
        sharex=True,
        sharey=True,
        layout="constrained",
    )

    def pane(a, v, title, cmap, lo, hi):
        a.set_facecolor("#e6eaef")
        im = a.imshow(
            v,
            origin="lower",
            extent=(0.295, 1.495, 0.5, 10.5),
            aspect="auto",
            cmap=cmap,
            vmin=lo,
            vmax=hi,
            interpolation="nearest",
        )
        a.set_title(title, fontsize=9, loc="left")
        a.axvline(1.15, c="#242424", lw=0.8, ls="--")
        a.set_yticks([1, 4, 7, 10])
        a.tick_params(labelsize=8)
        fig.colorbar(im, ax=a, pad=0.02, shrink=0.9).ax.tick_params(labelsize=7)

    vmax = max(100, 50 * np.ceil(np.nanmax(abs(maps["truth"])) / 50))
    pane(ax[0, 0], maps["truth"], "Measured change (eV)", "RdBu_r", -vmax, vmax)
    pane(ax[0, 1], maps["support"], "Available shots (of 72)", "viridis", 0, 72)
    ax[0, 2].set_axis_off()
    ax[0, 2].text(
        0,
        0.9,
        "Dashed: R = 1.15 m\nGrey: fewer than ten shots\nBlue at right: lower MAE than Local\nFrame 1: 0–2 ms after beam onset\nSubsequent frames: 5 ms apart",
        va="top",
        fontsize=9,
        transform=ax[0, 2].transAxes,
    )
    for i, k in enumerate(models, 1):
        pane(ax[i, 0], maps[k + "_change"], f"{k}  /  change (eV)", "RdBu_r", -vmax, vmax)
        pane(ax[i, 1], maps[k + "_bias"], "Prediction − observation (eV)", "RdBu_r", -120, 120)
        pane(ax[i, 2], maps[k + "_diff"], "MAE − Local MAE (eV)", "RdBu_r", -60, 60)
    fig.supxlabel("Thomson major radius (m)", fontsize=10)
    fig.supylabel("Post-onset frame", fontsize=10)
    fig.suptitle("Sustained heating  /  Electron temperature at native channels", fontsize=14)
    path = out / "02-response.png"
    fig.savefig(path, dpi=130)
    plt.close(fig)
    with Image.open(path) as img:
        img.convert("RGB").quantize(256).save(path, optimize=True)


def timing_plot(out, table, models):
    import matplotlib.pyplot as plt
    from PIL import Image

    fig, axes = plt.subplots(3, 1, figsize=(10, 7), sharex=True, layout="constrained")
    for a, title, metric in zip(
        axes,
        ["Peak MAE difference (eV)", "Arrival MAE difference (ms)", "Joint arrivals (shots)"],
        ["peak", "arrival", "n"],
        strict=True,
    ):
        if metric != "n":
            a.axhline(0, color="0.35", lw=0.9)
        for k in models:
            if k == "local":
                continue
            vals = []
            for cm in WIDTHS:
                if 3 not in table[cm]:
                    vals.append(np.nan)
                    continue
                c = table[cm][3]["contrasts"][k + "-local"]
                vals.append(c["arrival"]["n_shots"] if metric == "n" else c[metric].get("delta", np.nan))
            a.plot(np.array(WIDTHS) / 100, vals, ".-", label=k, linewidth=1.3, markersize=7)
        a.axvline(1.15, c="0.5", ls="--", lw=1)
        a.set_title(title, fontsize=10, loc="left")
        a.grid(alpha=0.18)
    axes[0].legend(ncol=len(models) - 1, fontsize=8)
    axes[2].axhline(MIN, c="0.45", lw=0.7)
    axes[2].set_xlabel("Band center, major radius (m)   /   ± 0.02 m")
    fig.suptitle("Sustained beam starts  /  model minus Local, 3 SD threshold", fontsize=14)
    path = out / "02-bands.png"
    fig.savefig(path, dpi=120)
    plt.close(fig)
    with Image.open(path) as img:
        img.convert("RGB").quantize(256).save(path, optimize=True)


def run(controls):
    models = PLAN["contrasts"]["maps"]
    out = PUBLIC if controls else PRIVATE / "baseline-maps"
    out.mkdir(exist_ok=True, parents=True)
    if not controls:
        models = models[:4]
    w, old = cases("sustained")
    with np.load(PRIVATE / "history-sustained.npz") as f:
        np.testing.assert_array_equal(w.shot_id, f["ids"])
        h = f["history"]
        offsets = f["target_offset_ms"][:, 0]
        cuts = f["cut_offset_ms"]
    np.testing.assert_allclose(
        w.channel_coords,
        np.broadcast_to(np.arange(30, 150) / 100, w.channel_coords.shape),
        rtol=0,
        atol=1e-8,
    )
    if len(np.unique(w.shot_id)) != len(w.shot_id):
        raise ValueError("Repeated shots")
    np.testing.assert_allclose(band(h, w.channel_coords[0], CFG), old)
    pred = {}
    worst = 0
    for name in models:
        with np.load(PRIVATE / f"response-sustained-{name}.npz") as f:
            np.testing.assert_array_equal(w.shot_id, f["ids"])
            pred[name] = f["pred"]
            worst = max(worst, float(f["max_disc"]))
            np.testing.assert_array_equal(
                np.isfinite(pred[name]), np.broadcast_to(w.target_mask[..., 0], pred[name].shape)
            )
            if len(pred[name]) != len(SEEDS):
                raise ValueError("Missing seeds")
    maps = native(w.target_y[..., 0], h, pred)
    np.savez_compressed(PRIVATE / "native-maps.npz", **maps)
    table = scan(w, h, pred)
    if table[115]["eligible"] != 72:
        raise ValueError("Lost reference cohort")
    for name in models:
        if name == "local" or name in PLAN["arms"]:
            continue
        ref = json.loads((PRIVATE.parent / "full/campaign/summary.json").read_text())
        for sd in (2, 3, 4):
            for m, metric in [("arrival", "arrival_errors_ms"), ("peak", "peak_errors_eV")]:
                a = ref["pulses"]["sustained"][f"{sd}sd"][name + " minus local"][metric]
                b = table[115][sd]["contrasts"][name + "-local"][m]
                assert a["n_shots"] == b["n_shots"] and abs(a["delta"] - b["delta"]) < 0.001
    save_json(
        out / "02-bands.json",
        {
            "models": models,
            "seeds": SEEDS,
            "first_frame_ms": np.quantile(offsets, [0, 0.5, 1]).tolist(),
            "cut_offset_ms": np.quantile(cuts, [0, 0.5, 1]).tolist(),
            "valid_native_cells": int(np.isfinite(maps["truth"]).sum()),
            "n_native_cells": int(maps["truth"].size),
            "max_peak_discrepancy_eV": worst,
            "bands": table,
        },
    )
    print("Validated 1.15 m. Max absolute peak error discrepancy:", worst, flush=True)
    panels(out, maps, models)
    timing_plot(out, table, models)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--with-controls", action="store_true")
    run(parser.parse_args().with_controls)
