"""Sensitivity to missing initial profiles, failures and learning curves on the pilot cohort."""

import json

import numpy as np

from tokop.data.tokamark import prepared
from tokop.data.windows import PROFILES, normalization
from tokop.metrics.scores import baseline, paired, score
from tokop.run import save_json


def load_predictions(run, val):
    result = np.empty_like(val.target_y)
    for sid in np.unique(val.shot_id):
        idx = val.shot_id == sid
        with np.load(run / "predictions" / f"{sid}.npz") as f:
            np.testing.assert_array_equal(f["window_index"], val.window_index[idx])
            np.testing.assert_array_equal(f["target"], val.target_y[idx])
            result[idx] = f["pred"]
    return result


def diagnostics(runs, metrics):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    val, stats, cohort = prepared("val")
    if any(m["cohort"]["val_sha256"] != cohort["val_sha256"] for m in metrics.values()):
        raise ValueError("Current audit does not match these runs")
    from tokamark.tasks import get_signals_metadata

    _, std = normalization(get_signals_metadata(), PROFILES)
    persist = baseline(val, stats, "persistence")
    present = val.profile_x_mask.any((1, 2))
    observed = val.take(present)
    base = score(observed, persist[present], stats, True)
    results = {}
    curves = {}
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
    lead = np.arange(5, 51, 5)

    def errors(pred):
        return np.nanmean((pred - val.target_y) ** 2, axis=(1, 2)) ** 0.5 / std

    for key, m in metrics.items():
        name = m["model"] + (" (zero)" if m.get("zero_actuators") else "")
        y = load_predictions(runs / key, val)
        # Window-level diagnostic only; not a substitute for the shot hierarchy.
        delta = (errors(y) - errors(persist)).mean(-1)
        worst = int(np.argmax(delta))
        conditional = score(observed, y[present], stats, True)
        results[key] = {
            "observed_input_windows": int(present.sum()),
            "observed_input_nrmse": conditional["nrmse"],
            "observed_vs_persistence": paired(conditional["per_shot"], base["per_shot"]),
            "windows_lost_to_persistence": int((delta > 0).sum()),
            "worst_window_delta": float(delta[worst]),
            "worst_shot": int(val.shot_id[worst]),
            "worst_window": int(val.window_index[worst]),
        }
        if name == "mean":
            continue
        path = runs / key / "curve.json"
        if path.exists():
            curves[key] = json.loads(path.read_text())
            axes[0, 0].plot(
                [r["epoch"] for r in curves[key]], [r["val_nrmse"] for r in curves[key]], label=name
            )
            axes[0, 1].plot(np.arange(len(delta)), np.sort(delta), label=name)
        for j in range(2):
            rmse = [row[j] for row in m["by_lead"]["rmse"]]
            axes[1, j].plot(lead, rmse, label=name)
    axes[0, 1].axhline(0, linestyle="--", color="k", lw=0.8)
    axes[0, 0].set(xlabel="Epoch", ylabel="Shot NRMSE")
    axes[0, 1].set(xlabel="Window rank within model", ylabel="Window NRMSE minus persistence")
    axes[1, 0].set(xlabel="Lead (ms)", ylabel="Temperature RMSE (eV)")
    axes[1, 1].set(xlabel="Lead (ms)", ylabel="Density RMSE (release scale)")
    axes[1, 0].legend(fontsize=8, ncol=2)
    fig.suptitle("MAST temporal validation subset · task 3-1")
    fig.savefig(runs / "diagnostics.png", dpi=150)
    plt.close(fig)
    save_json(runs / "sensitivity.json", results)
    save_json(runs / "curves.json", curves)
