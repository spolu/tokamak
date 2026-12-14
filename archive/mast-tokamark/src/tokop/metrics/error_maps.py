"""Post-hoc native diagnostic errors, with seeds nested within each shot."""

import argparse

import numpy as np

from tokop.data.windows import CONTROLS, PROFILES
from tokop.metrics.scores import baseline, paired
from tokop.metrics.slices import groups, shot_rmse
from tokop.metrics.study import MODELS, SEEDS, Study
from tokop.models.operator import ABLATIONS
from tokop.run import save_json

COMPARATORS = ("local", "attention", "cnn_lstm")


def diagnostic_groups(w):
    yield from groups(w)
    # Hold the exact window/channel support fixed across all ten leads.
    common = w.profile_x_mask & w.target_mask.all(1)
    for i in (0, 9):
        yield f"common_{5 * (i + 1)}ms", common[:, None] & (np.arange(10) == i)[None, :, None, None]
    observed = w.profile_x_mask.sum((1, 2))
    for key, keep in [
        ("complete", observed == 240),
        ("partial", (observed > 0) & (observed < 240)),
        ("missing", observed == 0),
    ]:
        yield f"origin_{key}", keep[:, None, None, None]
    # Range of 5 ms block means across history and replay; never infer control intent.
    power = w.actuator_x[..., CONTROLS.index("summary-power_nbi")].reshape(-1, 11, 20).mean(2)
    spread = np.ptp(power, axis=1)
    yield "nbi_transition", (spread >= 5e5)[:, None, None, None]
    yield "nbi_steady", (spread < 1e5)[:, None, None, None]


def mean_cell_rmse(squared, inverse, count):
    sums = np.zeros_like(count, dtype=np.float64)
    np.add.at(sums, inverse, np.nan_to_num(squared))
    rmse = np.sqrt(sums / count.clip(min=1))
    return rmse.sum(0) / (count > 0).sum(0).clip(min=1)


def plot(maps, coverage, coords, comparators, out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import CenteredNorm

    fig, axes = plt.subplots(2, 3, figsize=(12, 6), layout="constrained", sharex=True, sharey=True)
    for j, unit in enumerate(("eV", "10¹⁸ release units")):
        diffs = [(maps["fno"] - maps[m])[..., j].T / (1e18 if j else 1) for m in comparators]
        visible = coverage[..., j].T >= 10
        scale = np.percentile(np.abs(np.stack(diffs)[:, visible]), 98)
        for col, (name, diff) in enumerate(zip(comparators, diffs, strict=True)):
            ax = axes[j, col]
            ax.set_facecolor("#dddddd")
            im = ax.pcolormesh(
                np.arange(5, 51, 5),
                coords,
                np.ma.masked_where(~visible, diff),
                cmap="RdBu_r",
                norm=CenteredNorm(halfrange=scale),
                shading="nearest",
            )
            if not j:
                ax.set_title(f"Fourier − {name}")
            else:
                ax.set_xlabel("Lead (ms)")
            if not col:
                ax.set_ylabel("Thomson R (m)")
        fig.colorbar(
            im, ax=axes[j], label=f"{('Temperature', 'Density')[j]} Δ RMSE ({unit})", extend="both"
        )
    fig.suptitle("Mean shot RMSE · blue favors Fourier · grey <10 shots · 84 shots, 3 seeds")
    fig.savefig(out / "error_maps.png", dpi=160)
    plt.close(fig)


def analyze(*, ablations=False):
    study = Study(ablations=ablations)
    models = (*ABLATIONS, "local", "fno") if ablations else MODELS
    panels = ("dilated", "smooth", "fno4") if ablations else COMPARATORS
    w = study.windows
    if not np.allclose(w.channel_coords, w.channel_coords[0]):
        raise ValueError("Cannot pool different diagnostic grids")
    _, inverse = np.unique(w.shot_id, return_inverse=True)
    count = np.zeros((len(study.ids), *w.target_y.shape[1:]), dtype=int)
    np.add.at(count, inverse, w.target_mask)
    coverage = (count > 0).sum(0)
    result = {"shots": len(study.ids), "seeds": SEEDS, "groups": {}}
    slices = dict(diagnostic_groups(w))
    scores = {key: [{}, {}] for key in slices}
    maps = {}
    for name in (*models, "persistence"):
        cells = []
        for seed in SEEDS if name != "persistence" else (None,):
            pred = study.predictions(seed, name) if seed else baseline(w, study.stats, name)
            squared = (pred - w.target_y) ** 2
            cells.append(mean_cell_rmse(squared, inverse, count))
            for key, mask in slices.items():
                valid = w.target_mask & mask
                for j in range(2):
                    shot = shot_rmse(squared[..., j], valid[..., j], w.shot_id)
                    scores[key][j].setdefault(name, []).append(shot)
        maps[name] = np.mean(cells, axis=0)
    for key, mask in slices.items():
        valid = w.target_mask & mask
        row = {"windows": int(valid.any((1, 2, 3)).sum())}
        for j, signal in enumerate(PROFILES):
            mean = {
                name: {sid: float(np.mean([r[sid] for r in repeats])) for sid in repeats[0]}
                for name, repeats in scores[key][j].items()
            }
            stats = {"shots": len(mean["fno"]), "valid": int(valid[..., j].sum())}
            if stats["shots"]:
                stats["rmse"] = {name: float(np.mean(list(v.values()))) for name, v in mean.items()}
                for name in models:
                    if name == "fno":
                        continue
                    diff = paired(mean["fno"], mean[name])
                    stats[f"fno minus {name}"] = {k: diff[k] for k in ("delta", "ci95")}
            row[signal] = stats
        result["groups"][key] = row
    save_json(study.out / "errors.json", result)
    plot(maps, coverage, w.channel_coords[0], panels, study.out)
    print("Saved error maps and paired estimates to", study.out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ablations", action="store_true")
    analyze(ablations=parser.parse_args().ablations)
