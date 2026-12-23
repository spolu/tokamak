# /// script
# requires-python = ">=3.12"
# dependencies = ["matplotlib==3.11.2", "numpy==2.5.5", "typst==0.14.2"]
# ///
"""Compile the joint E10 / E9 review from public aggregate measurements only."""

import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib as mpl
import numpy as np
import typst

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize, TwoSlopeNorm
from matplotlib.ticker import PercentFormatter

HERE = Path(__file__).resolve().parent
E9 = HERE.parents[1] / "E9"
XL = HERE.parent / "xl"
INK, GRAY, LINE = "#142e43", "#456074", "#d8e3e7"
TEAL, RUST, BLUE = "#00776e", "#b44b20", "#28618d"


def data(path):
    return json.loads(path.read_bytes())


def rows(name, **conditions):
    with (E9 / (name + ".csv")).open() as f:
        return [r for r in csv.DictReader(f) if all(r[k] == str(v) for k, v in conditions.items())]


def check(x, reference, tol=0.00005):
    np.testing.assert_allclose(x, reference, atol=tol, rtol=0)


def axes(ax, grid="y"):
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, pad=4, colors=GRAY, labelsize=8.2)
    if grid:
        ax.grid(axis=grid, lw=0.5, color=LINE)


def label(ax, name):
    ax.set_title(name, loc="left", weight="bold", pad=7, size=9.1)


def save(fig, path):
    fig.savefig(path, format="svg", metadata={"Date": None})
    plt.close(fig)


def timing(tmp, chosen):
    fig, grid = plt.subplots(1, 2, figsize=(7, 2.7), sharey=True)
    fig.subplots_adjust(left=0.095, right=0.898, bottom=0.2, top=0.858, wspace=0.10)
    norm = Normalize(-0.16, 0.64)
    color = LinearSegmentedColormap.from_list(
        "delay", [(0, "#c26236"), (0.2, "#fbfaf5"), (0.41, "#53b4a9"), (0.66, TEAL), (1, INK)]
    )
    for ax, field, title in zip(
        grid, ("v_rms", "ni_rms"), ("Radial E×B velocity RMS", "Ion density RMS"), strict=True
    ):
        axes(ax, None)
        label(ax, title)
        table = rows("delays", panel="validation", field=field)
        v = {(int(r["cell"]), int(r["delay_us"])): float(r["mean_r"]) for r in table}
        m = np.array([[v[c, t] for t in range(-48, 49, 2)] for c in range(1, 35)])
        im = ax.imshow(
            m,
            cmap=color,
            norm=norm,
            origin="lower",
            extent=(-49, 49, 0.5, 34.5),
            interpolation="nearest",
            aspect="auto",
        )
        ax.axhline(12, c=INK, lw=0.6, ls=(0, (4, 3)))
        ax.axvline(0, c=INK, lw=0.7, ls=":")
        for r in chosen:
            if r["field"] != field:
                continue
            c, t = int(r["cell"]), int(r["delay_us"])
            check([v[c, t], v[c, -t]], [float(r["forward"]), float(r["reverse"])])
            ax.scatter(t, c, s=26, edgecolor=INK, facecolor="none", lw=1)
        ax.set(xticks=[-40, -20, 0, 20, 40], yticks=[3, 6, 12, 16, 19, 26, 32])
    grid[0].set_ylabel("Radial cell (outward ↑)")
    c = fig.colorbar(
        im, cax=fig.add_axes([0.92, 0.20, 0.013, 0.658]), ticks=[-0.1, 0, 0.2, 0.4, 0.6]
    )
    c.outline.set_visible(False)
    c.ax.tick_params(length=0, pad=3, labelsize=7.6, colors=GRAY)
    c.ax.set_title("r", fontsize=8, color=GRAY)
    fig.text(
        0.49,
        0.024,
        "Ring time − separatrix flux time (µs)     /     positive: the ring follows",
        ha="center",
        color=GRAY,
    )
    save(fig, tmp / "timing.svg")


def pilot(tmp):
    p = data(HERE.parent / "pilot.json")
    check([p["weights"][k]["weight"]["plane_overlap"] for k in ("initial", "h1")], [0.0202, 0.7884])
    heads = p["check"]["head_cuts"]
    i = heads["index"]
    check(
        [1 - heads["gain"][i] / heads["gain"][0], heads["mse"][i] / heads["mse"][0]],
        [0.725, 2.38],
        0.004,
    )
    check(
        1 - np.mean(p["parity"]["average1"]["mse"]) / np.mean(p["parity"]["intact"]["mse"]), 0.0618
    )
    edits = p["check"]["edits"]
    mse = {k: np.mean(v["by_field"]) for k, v in edits.items()}
    costs = [100 * (mse[k] / mse["intact"] - 1) for k in ("mean", "xy_pair", "x", "y", "z")]
    follow = p["followup"]
    errors = [
        np.mean(follow["by_run"][k], axis=0)[0]
        for k in ("copy", "kernel", "zero", "unit_kernel", "instant")
    ]
    if sum(follow["origins"]) != 3582:
        raise ValueError("Pilot origin count changed")
    check(1 - errors[-1] / errors[0], 0.632, 0.001)
    fig = plt.figure(figsize=(7, 2.07))
    for x, head, labels, values, right, marks, focus in [
        (
            0.13,
            "Remove a learned input direction",
            ["Mean φ", "Both x, y", "Radial x", "Binormal y", "Parallel z"],
            costs,
            84,
            "MSE increase (%)",
            1,
        ),
        (
            0.668,
            "Predict density without the network",
            ["Persistence", "Raw lags", "Zero fluct.", "Unit-sum lags", "Plain drift"],
            errors,
            0.094,
            "Fluctuation MSE",
            4,
        ),
    ]:
        ax = fig.add_axes([x, 0.23, 0.321, 0.58])
        axes(ax, "x")
        colors = ["#b5c8d2"] * 5
        colors[focus] = RUST if focus == 1 else TEAL
        b = ax.barh(np.arange(5), values, height=0.6, color=colors)
        ax.bar_label(
            b,
            labels=[
                (f"{v:.1f}%" if v >= 1 else f"{v:.2f}%") if focus == 1 else f"{v:.4f}"
                for v in values
            ],
            padding=2,
            fontsize=7.9,
        )
        ax.set(
            yticks=np.arange(5),
            yticklabels=labels,
            xlim=(0, right),
            xlabel=marks,
            xticks=[0, 20, 40, 60] if focus == 1 else [0, 0.02, 0.04, 0.06],
        )
        ax.invert_yaxis()
        fig.text(x - 0.122, 0.919, head, fontsize=9.1, weight="bold")
    save(fig, tmp / "pilot.svg")


def slopes(tmp, atlas, law):
    # Post-hoc: pair slopes by simulation, not by their sorted ranks. The two
    # eight-run geometry groups and their order are fixed in the E9 run manifest.
    validation = law["validation"]
    ref = validation["sites"]["12"]
    ids = validation["order"]
    if ids != atlas["runs"]["validation"] or ids != [
        f"{i:05d}" for i in [*range(44, 52), *range(224, 228), *range(252, 256)]
    ]:
        raise ValueError("Unpaired validation simulations")
    a = atlas["validation"]["wave"]["P"]
    u, v = np.array(a["slopes"]), np.array(ref["slope_by_run"])
    check(
        [atlas["pilot"]["wave"]["P"]["slope"], np.median(u), np.median(v), a["cosine"]],
        [0.5691, 0.5334, 0.5442, 0.9214],
    )
    fixed = atlas["validation"]["wave"]["fixed_v"]["cosine"]
    check(fixed, 0.880, 0.0006)
    if fixed <= max(atlas["validation"]["rotations"]["fixed_v"]["cosine"]):
        raise ValueError("Rotation control changed")

    def pearson(s):
        return float(np.corrcoef(u[s], v[s])[0, 1])

    groups = [slice(0, 8), slice(8, 16)]
    r = [pearson(s) for s in groups]
    loo = [pearson(np.arange(16) != i) for i in range(16)]
    check(
        [pearson(slice(None)), *r, min(loo), max(loo)], [0.619, 0.886, -0.054, 0.308, 0.687], 0.0006
    )
    fig, grid = plt.subplots(1, 2, figsize=(7, 2.35), sharey=True)
    fig.subplots_adjust(left=0.095, right=0.975, bottom=0.226, top=0.805, wspace=0.16)
    for j, (ax, sel, shape) in enumerate(
        zip(grid, groups, ["κ = 1.2,  |δ| = 0.15", "κ = 1.8,  |δ| = 0.60"], strict=True)
    ):
        axes(ax, "both")
        ax.plot([0.43, 0.68], [0.43, 0.68], color=GRAY, ls="--", lw=0.8)
        ax.axhline(0.5691, color=RUST, ls=":", lw=1.1)
        ax.scatter(u[sel], v[sel], color=TEAL, s=31, edgecolor="white", linewidth=0.6, zorder=4)
        ax.set(
            xlim=(0.435, 0.685),
            ylim=(0.435, 0.685),
            xticks=[0.45, 0.50, 0.55, 0.60, 0.65],
            yticks=[0.45, 0.50, 0.55, 0.60, 0.65],
        )
        label(ax, shape)
        ax.text(
            0.98,
            1.076,
            f"r = {r[j]:+.2f}".replace("-", "−"),
            color=TEAL,
            ha="right",
            transform=ax.transAxes,
            weight="bold",
            fontsize=9,
        )
    grid[0].set_ylabel("Gkeyll block slope")
    fig.text(
        0.53,
        0.04,
        "FAFT derivative slope   /   one point per validation simulation",
        ha="center",
        color=GRAY,
    )
    save(fig, tmp / "slopes.svg")


def heat(tmp, law):
    sites = law["validation"]["sites"]
    d = sites["12"]
    m = {k: np.array(v) for k, v in d["mean_by_run"].items()}
    check(m["par"] + m["perp"], m["Q"], 1e-10)
    check((2 * m["par"] - m["perp"]) / 3, m["P"], 1e-10)
    check([m[k].mean() for k in ("par", "perp", "Q", "P")], [4.0645, -5.4153, -1.3508, 4.5147])
    check([d["expected_signs"], d["negative_Q"], d["now"]["Q"]["wave"]["sign"]], [320, 251, 69])
    check(
        [sites[k]["now"]["P"]["wave"]["normalized_mae"] for k in ("5", "12", "26")],
        [2.2235, 0.1335, 1.9963],
    )
    names = ["gradient", "wave", "scalar", "signed"]
    vals = np.array([[d[t]["P"][k]["normalized_mae"] for k in names] for t in ["now", "ahead"]])
    persistence = d["ahead"]["P"]["persistence"]["normalized_mae"]
    check(vals, [[0.0916, 0.1335, 0.1800, 0.3819], [0.3223, 0.3495, 0.3843, 0.5142]], 0.0001)
    check(persistence, 0.3203)
    diagnostic = data(XL / "diagnosis.json")["validation_B"]
    stale = [
        [f"{diagnostic['gradient_' + k]['normalized_mae']:.1%}" for k in row]
        for row in [("current", "old_flux"), ("old_profile", "both_old")]
    ]
    check(
        [diagnostic[k]["mean"] for k in ("linear", "mean_v", "triple", "grad_b")],
        [4.668, -0.027, 0.008, -0.072],
        0.0006,
    )
    q = diagnostic["Q_gradient"]
    check([q["predicted_mean"], q["predicted_mean"] - q["bias"]], [0.009, -1.248], 0.0006)
    check(diagnostic["P"]["mean"], 4.577, 0.0006)
    check(data(XL / "crosscheck.json")["validation"]["now"], vals[0, 1], 1e-7)
    fig, ax = plt.subplots(figsize=(7, 2.12))
    fig.subplots_adjust(left=0.075, right=0.995, bottom=0.17, top=0.812)
    axes(ax)
    for i, (name, col) in enumerate([("Same 20 µs", TEAL), ("Next 20 µs", RUST)]):
        b = ax.bar(np.arange(4) + (i - 0.5) * 0.352, vals[i], 0.332, color=col, label=name)
        ax.bar_label(b, labels=[f"{v:.1%}" for v in vals[i]], padding=2, fontsize=8.3)
    ax.set(
        ylim=(0, 0.603),
        yticks=[0, 0.2, 0.4, 0.6],
        xticks=np.arange(4),
        xticklabels=[
            "Local gradients",
            "FAFT coefficient",
            "Scalar temperature",
            "Full particle flux",
        ],
    )
    ax.axhline(
        persistence,
        c=INK,
        ls=(0, (3, 3)),
        label=f"Next-block persistence: {persistence:.1%}",
        lw=1,
        zorder=1,
    )
    ax.yaxis.set_major_formatter(PercentFormatter(1, 0))
    fig.text(0.007, 0.93, "Normalized MAE", weight="bold")
    fig.legend(
        ncol=3,
        loc="upper right",
        frameon=False,
        bbox_to_anchor=(1, 1.014),
        handlelength=1.45,
        columnspacing=1.4,
        handletextpad=0.5,
    )
    save(fig, tmp / "heat.svg")
    return stale


def forecast(tmp):
    contrasts = rows("contrasts", target="turbulent")
    lookup = {
        (r["method"], r["base"], r["added"], r["horizon_us"]): float(r["all"]) for r in contrasts
    }
    pairs = [
        ("A", "D", "Local RMS"),
        ("F0", "F", "Four frames vs one"),
        ("R0", "R", "Past particle flux"),
        ("F", "Fall", "All mean profiles"),
        ("R", "Near", "Nearby rings"),
        ("Near", "Both", "Distant rings"),
        ("Stale", "Both", "Fresh vs old distant rings"),
    ]
    scores = {
        (r["method"], r["view"]): r
        for r in rows("scores", target="turbulent", subset="all", horizon_us=20)
    }
    check([int(r["origins"]) for r in scores.values()], 2016)
    check([int(r["bursts"]) for r in scores.values()], 159)
    check([int(r["reversals"]) for r in scores.values()], 0)
    stale = rows("stale", delayed="electric", horizon_us=20)
    if len(stale) != 1 or int(stale[0]["wins"]) != 15:
        raise ValueError("Changed electric amplitude timing check")
    check(float(stale[0]["all"]), 0.0726)
    check(
        [float(scores["transformer", "Near"][k]) for k in ("recall", "false_positive")],
        [0.132, 0.013],
        0.0006,
    )
    result = []
    for method, view in [
        ("baseline", "mean"),
        ("baseline", "repeat"),
        ("ridge", "A"),
        ("ridge", "D"),
        ("transformer", "A"),
        ("transformer", "D"),
        ("transformer", "Near"),
    ]:
        r = scores[method, view]
        result.append(
            [
                f"{float(r['rmse']):.3f}",
                f"{float(r['mae']):.3f}",
                *[f"{float(r[k]):.1%}".replace("-", "−") for k in ("skill", "within")],
            ]
        )
    fig, grid = plt.subplots(1, 2, figsize=(7, 2.56), sharey=True)
    fig.subplots_adjust(left=0.244, right=0.996, bottom=0.025, top=0.76, wspace=0.105)
    colors = LinearSegmentedColormap.from_list("error", ["#a7451c", "#f8f9f8", "#00796d"])
    norm = TwoSlopeNorm(vmin=-0.20, vcenter=0, vmax=0.12)
    for ax, method, label_text in zip(
        grid, ["ridge", "transformer"], ["Ridge", "Transformer"], strict=True
    ):
        axes(ax, None)
        matrix = np.array(
            [
                [lookup[method, left, right, h] for h in ("10", "20", "50")]
                for left, right, _ in pairs
            ]
        )
        check(matrix[0, 1], 0.0506 if method == "ridge" else 0.0949, 0.0006)
        for i, (left, right, _) in enumerate(pairs):
            check(
                matrix[i, 1],
                1
                - (float(scores[method, right]["rmse"]) / float(scores[method, left]["rmse"])) ** 2,
                1e-7,
            )
        ax.imshow(matrix, cmap=colors, norm=norm, aspect="auto")
        ax.set(
            xticks=np.arange(3),
            xticklabels=["10 µs", "20 µs", "50 µs"],
            yticks=np.arange(7),
            yticklabels=[r[2] for r in pairs],
        )
        ax.xaxis.tick_top()
        ax.set_title(label_text, weight="bold", pad=6, fontsize=9.3)
        for (i, j), v in np.ndenumerate(matrix):
            ax.text(
                j,
                i,
                f"{v * 100:+.1f}".replace("-", "−"),
                color="white" if abs(norm(v) - 0.5) > 0.295 else INK,
                va="center",
                ha="center",
                size=8.5,
            )
        ax.hlines(np.arange(0.5, 6), -0.5, 2.5, color="white", lw=1.6)
        ax.vlines([0.5, 1.5], -0.5, 6.5, color="white", lw=1.6)
    save(fig, tmp / "skill.svg")
    return result


def direction(tmp, chosen):
    fig, grid = plt.subplots(1, 2, figsize=(7, 2.35))
    fig.subplots_adjust(left=0.067, right=0.99, top=0.813, bottom=0.23, wspace=0.226)
    for ax in grid:
        axes(ax)
        ax.axhline(0, lw=0.65, c=GRAY)
    ax = grid[0]
    label(ax, "Current velocity RMS vs next 20 µs of G")
    for group, color, name in [("pilot", GRAY, "Pilot"), ("validation", TEAL, "Validation")]:
        obs = rows("lags", field="v_rms", panel=group, lag_us=0, horizon_us=20)
        x, y = np.array([(int(r["cell"]), float(r["r_mean"])) for r in obs]).T
        if int(x[y.argmax()]) != 10:
            raise ValueError("Pilot location did not transfer")
        ax.plot(x, y, color=color, lw=1.5, label=name, ls="--" if group == "pilot" else "-")
        ax.scatter(10, y[9], s=22, color=color, zorder=4)
    ax.axvline(12, c=INK, lw=0.65, ls=":")
    ax.set(
        xticks=[1, 6, 12, 18, 26, 34],
        yticks=[-0.1, 0, 0.1, 0.2, 0.3, 0.4],
        xlabel="Cell   /   separatrix at 12",
    )
    ax = grid[1]
    label(ax, "Velocity RMS vs instantaneous G")
    for c, col, ls in [(16, TEAL, "-"), (26, RUST, "--")]:
        obs = rows("delays", field="v_rms", panel="validation", cell=c)
        x, y = np.array([(int(r["delay_us"]), float(r["mean_r"])) for r in obs]).T
        ax.plot(x, y, color=col, lw=1.5, label=f"Cell {c}", ls=ls)
        k = next(
            int(r["delay_us"]) for r in chosen if int(r["cell"]) == c and r["field"] == "v_rms"
        )
        ax.scatter(k, y[x == k], s=23, color=col, zorder=4)
        ax.scatter(-k, y[x == -k], s=23, facecolor="white", edgecolor=col, zorder=4)
    ax.axvline(0, c=INK, lw=0.65, ls=":")
    ax.set(
        xlabel="Ring time − flux time (µs)",
        xticks=[-40, -20, 0, 20, 40],
        yticks=[-0.1, 0, 0.1, 0.2],
        ylim=(-0.11, 0.245),
    )
    for ax, loc in zip(grid, ("upper right", "upper left"), strict=True):
        ax.legend(
            loc=loc,
            fontsize=7.6,
            handlelength=1.3,
            frameon=False,
            handletextpad=0.4,
            borderaxespad=0.12,
        )
    save(fig, tmp / "lead.svg")
    ordered = []
    for r in chosen:
        count = int(r["wins"])
        a, b = float(r["forward"]), float(r["reverse"])
        check(a - b, float(r["difference"]))
        if int(r["cell"]) == 10:
            continue
        ordered.append(
            [
                f"+{r['delay_us']}",
                f"{a:.3f}",
                f"{b:.3f}",
                f"{float(r['detrended_difference']):+.3f}",
                f"{count}/16",
            ]
        )
    if len(ordered) != 6 or ordered[0][-1] != "15/16":
        raise ValueError("Changed direction tests")
    return ordered


def network(tmp, atlas):
    sensitivity = data(E9 / "faft.json")
    ablation = np.array(atlas["interventions"]["ablation"]["errors"])
    delta = ablation[1:, 0] - ablation[0, 0]
    check(atlas["interventions"]["thermal"]["gap12_0"]["slope"], 0.069, 0.0006)
    check(
        [sensitivity["20"]["first_DC"]["fraction"], sensitivity["20"]["head_2_9"]["fraction"]],
        [0.5225, 0.2191],
    )
    check([ablation[0, 0], ablation[9, 0]], [0.4762, 0.6176])
    check(ablation[9, -1] / ablation[0, -1] - 1, 0.0226, 0.0001)
    fig, grid = plt.subplots(1, 2, figsize=(7, 2.25))
    fig.subplots_adjust(left=0.076, right=0.982, top=0.81, bottom=0.235, wspace=0.28)
    ax = grid[0]
    axes(ax)
    label(ax, "G sensitivity by input radius")
    ax.axvspan(9.5, 14.5, color="#e7eff3")
    for h, c in [("2", TEAL), ("20", RUST)]:
        v = sensitivity[h]
        check([v[k]["rank"] for k in ("first_DC", "head_2_9")], [1, 1])
        y = np.array(v["all_energy"]["cell"])
        check(y.sum(), 1)
        ax.plot(y, lw=1.7, color=c, ls="-" if h == "2" else "--", label=h + " µs")
    ax.set(
        xlim=(0, 35),
        xticks=[0, 6, 12, 18, 24, 30, 35],
        yticks=[0, 0.1, 0.2, 0.3],
        xlabel="Cell   /   shaded: 10–14",
    )
    ax.legend(loc="upper right", frameon=False, fontsize=8, handlelength=1.5)
    ax.yaxis.set_major_formatter(PercentFormatter(1, 0))
    ax = grid[1]
    axes(ax)
    label(ax, "Change in P error after a head cut")
    x = np.arange(1, 18)
    ax.axhline(0, lw=0.7, c=GRAY)
    ax.bar(x, delta, color=np.where(x == 9, RUST, "#7096ae"), width=0.72)
    ax.set(
        xlim=(0.3, 17.7),
        xticks=[1, 3, 5, 7, 9, 11, 13, 15, 17],
        ylim=(-0.027, 0.166),
        yticks=[0, 0.05, 0.1, 0.15],
        xlabel="Block 2   /   head number",
    )
    ax.text(10, 0.115, f"+{delta[8]:.3f}\nkW/m²", color=RUST, weight="bold", fontsize=8)
    save(fig, tmp / "network.svg")
    result = []
    for method, view in [
        ("baseline", "mean"),
        ("baseline", "repeat"),
        ("ridge", "D"),
        ("E3", "faft-zero-xl-400k"),
    ]:
        line = rows("warm", method=method, view=view)
        check([int(r["horizon_us"]) for r in line], [10, 20, 50])
        result.append([f"{float(r['rmse']):.3f}" for r in line])
    transfer = data(XL / "transfer.json")
    check(
        [transfer["20"][k]["mae"] for k in ("direct", "wave", "A_mean")],
        [1.278, 1.270, 1.301],
        0.0006,
    )
    check(transfer["20"]["wave"]["wins_vs_direct"], 7)
    return result


def build():
    mpl.rcParams.update(
        {
            "text.color": INK,
            "font.size": 8.3,
            "axes.labelcolor": GRAY,
            "axes.titlecolor": INK,
            "svg.hashsalt": "tcv-ion-review",
            "svg.fonttype": "path",
        }
    )
    atlas, law = [data(XL / (k + ".json")) for k in ("atlas", "law")]
    chosen = rows("direction", panel="validation")
    if [(r["field"], int(r["cell"])) for r in chosen] != [
        ("v_rms", x) for x in (10, 16, 19, 26)
    ] + [("ni_rms", x) for x in (16, 19, 26)]:
        raise ValueError("Changed pilot delay order")
    warm = rows("warm-direction", field="six_outer")
    check([float(r["difference"]) for r in warm], [0.1304, 0.1394, 0.1208, 0.1137])
    with TemporaryDirectory() as work:
        tmp = Path(work)
        timing(tmp, chosen)
        pilot(tmp)
        slopes(tmp, atlas, law)
        result = {
            "stale": heat(tmp, law),
            "scores": forecast(tmp),
            "order": direction(tmp, chosen),
            "warm": network(tmp, atlas),
        }
        (tmp / "tables.json").write_text(json.dumps(result, allow_nan=False))
        src = tmp / "review.typ"
        src.write_bytes((HERE / src.name).read_bytes())
        pdf, warnings = typst.compile_with_warnings(
            src, ignore_system_fonts=True, font_paths=[str(Path(mpl.get_data_path()) / "fonts/ttf")]
        )
        if warnings:
            raise ValueError([str(w) for w in warnings])
        (HERE / "TCV-ion-transport.pdf").write_bytes(pdf)
        print(
            "Checked E10 pilot and XL, 16 paired slopes, E9 scores, delay controls and warm forecasts.",
            len(pdf),
            "bytes",
        )


if __name__ == "__main__":
    try:
        build()
    except typst.TypstError as error:
        raise SystemExit(error.diagnostic) from error
