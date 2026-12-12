"""Temperature-to-temperature sensitivities at observed native inputs; no future profiles."""

import argparse
import copy
import time

import numpy as np
import torch

from tokop.data.windows import PROFILES, features, normalization
from tokop.metrics.scores import paired
from tokop.metrics.study import MIXERS, SEEDS, Study
from tokop.run import save_json

SOURCES = np.arange(5, 120, 10)
DISTANCE = np.abs(SOURCES[:, None] - np.arange(120))


def most_observed(w):
    # One origin per shot, most valid temperature channels, ties in upstream window order.
    coverage = w.profile_x_mask[..., 0].sum(1)
    indices = []
    for sid in np.unique(w.shot_id):
        idx = np.flatnonzero(w.shot_id == sid)
        best = idx[np.argmax(coverage[idx])]
        if coverage[best]:
            indices.append(best)
    return w.take(indices)


def temperature_columns(model, tensors, sources, batch_size):
    x, mask, controls, coords = tensors
    columns = []
    for i in range(0, len(x), batch_size):
        s = slice(i, i + batch_size)

        def forecast(initial, s=s):
            return model(initial, mask[s], controls[s], coords[s])[..., 0]

        outputs = []
        for source in sources:
            direction = torch.zeros_like(x[s])
            direction[:, source, 0] = mask[s, source, 0]
            # Both axes use the same T_e standard deviation; it cancels in dT/dT.
            _, tangent = torch.func.jvp(forecast, (x[s],), (direction,))
            outputs.append(tangent)
        columns.append(torch.stack(outputs, dim=1))
    return torch.cat(columns).detach().numpy()  # shot, source, lead, receiver


def finite_check(model, tensors, jac, w, std, batch_size):
    # Central difference ±1 eV at the closest measured probe to R=0.90 m.
    values = w.profile_x[:, SOURCES, 0]
    distances = abs(w.channel_coords[:, SOURCES] - 0.9)
    eligible = np.isfinite(values) & (values > 1.0)
    idx = np.flatnonzero(eligible.any(1))
    probe = np.where(eligible, distances, np.inf)[idx].argmin(1)
    # Tiny far-field responses can be below single-precision cancellation noise.
    # Preserve the float32-trained weights; only promote the central difference.
    model = copy.deepcopy(model).double()
    x, *rest = (t.double() for t in tensors)
    delta = torch.zeros_like(x)
    delta[idx, SOURCES[probe], 0] = 1 / std

    def forward(y):
        return torch.cat(
            [
                model(y[i : i + batch_size], *(t[i : i + batch_size] for t in rest))[..., 0]
                for i in range(0, len(y), batch_size)
            ]
        ).numpy()

    observed = ((forward(x + delta) - forward(x - delta)) * (std / 2))[idx]
    expected = jac[idx, probe]
    off_diag = DISTANCE[probe, None, :] > 0
    err = np.where(off_diag, observed - expected, 0.0)
    return {
        "shots": len(idx),
        "fd_precision": "float64",
        "off_diagonal_relative_l2": float(np.linalg.norm(err) / np.linalg.norm(expected * off_diag)),
        "far_mean_abs_fd": np.abs(observed)[
            np.broadcast_to(DISTANCE[probe, None, :] > 40, observed.shape)
        ]
        .mean()
        .item(),
        "far_mean_abs_ad": np.abs(expected)[
            np.broadcast_to(DISTANCE[probe, None, :] > 40, expected.shape)
        ]
        .mean()
        .item(),
    }


def distance_scores(jac, valid, region):
    support = valid[:, :, None] & region[None]
    count = support.sum((1, 2))
    if np.any(count == 0):
        raise ValueError("Missing probe support")
    return (np.abs(jac) * support[:, :, None, :]).sum((1, 3)) / count[:, None]


def plot(maps, out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm

    fig, axes = plt.subplots(
        len(maps), 3, figsize=(11, 8 * len(maps) / 3), sharex=True, sharey=True, layout="constrained"
    )
    for row, name in enumerate(maps):
        for col, t in enumerate((0, 4, 9)):
            ax = axes[row, col]
            array = np.ma.masked_where(DISTANCE == 0, maps[name][:, t]).T
            im = ax.imshow(
                np.maximum(array, 1e-6),
                origin="lower",
                interpolation="nearest",
                aspect="auto",
                extent=[0, 120, -0.5, 119.5],
                cmap="magma",
                norm=LogNorm(vmin=1e-6, vmax=0.1),
            )
            ax.set_xticks(SOURCES[::2])
            if row == 0:
                ax.set_title(f"{5 * (t + 1)} ms")
            if col == 0:
                ax.set_ylabel(name + " · output channel")
            if row == len(maps) - 1:
                ax.set_xlabel("Input probe channel")
    fig.suptitle("Mean |∂ predicted temperature / ∂ input temperature| · self terms omitted")
    fig.colorbar(im, ax=axes, label="eV/eV · floor 10⁻⁶")
    fig.savefig(out / "sensitivity.png", dpi=150)
    plt.close(fig)


def analyze(batch_size, *, ablations=False):
    study = Study(ablations=ablations)
    # Omit the zero-mode case: no intentional off-diagonal path for the relative FD check.
    names = ("dilated", "smooth", "fno1", "fno4", "fno", "fno24") if ablations else MIXERS
    w = most_observed(study.windows)
    valid = w.profile_x_mask[:, SOURCES, 0]
    tensors = features(w, study.stats, "benchmark_replay")
    _, std = normalization(study.stats, PROFILES)
    far, maps = {}, {}
    result = {
        "shots": len(w.shot_id),
        "sources": SOURCES.tolist(),
        "shots_per_source": valid.sum(0).tolist(),
        "origins": dict(zip(map(str, w.shot_id), w.window_index.tolist(), strict=True)),
        "models": {},
    }
    for name in names:
        checks = []
        magnitude = []
        for seed in SEEDS:
            t = time.perf_counter()
            model = study.model(seed, name)
            jac = temperature_columns(model, tensors, SOURCES, batch_size)
            if not np.isfinite(jac).all():
                raise ValueError("Non-finite derivative")
            check = finite_check(model, tensors, jac, w, std[0], batch_size)
            checks.append({"seed": seed, **check})
            magnitude.append(np.abs(jac))
            print(name, seed, round(time.perf_counter() - t, 1), check, flush=True)
        mag = np.mean(magnitude, axis=0, dtype=np.float64)
        maps[name] = mag.sum(0) / valid.sum(0)[:, None, None].clip(min=1)
        far[name] = distance_scores(mag, valid, DISTANCE > 40)
        result["models"][name] = {
            "finite_checks": checks,
            "far_gt40": far[name].mean(0).tolist(),
            "near_1_4": distance_scores(mag, valid, (DISTANCE > 0) & (DISTANCE <= 4)).mean(0).tolist(),
        }

    def final(k):
        return dict(zip(map(str, w.shot_id), far[k][:, -1].tolist(), strict=True))

    contrasts = (
        [(name, "fno") for name in names if name != "fno"]
        if ablations
        else [("attention", "local"), ("fno", "local"), ("fno", "attention")]
    )
    for name, ref in contrasts:
        diff = paired(final(name), final(ref))
        result["models"][name][f"far_50ms_minus_{ref}"] = {k: diff[k] for k in ("delta", "ci95")}
    save_json(study.out / "sensitivity.json", result)
    plot(maps, study.out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--batch-size", type=int, default=12)
    p.add_argument("--ablations", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(2)
    analyze(args.batch_size, ablations=args.ablations)
