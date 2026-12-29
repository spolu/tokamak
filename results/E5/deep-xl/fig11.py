"""TCV Figure 11 panels from the paired Deep XL terminal diagnostics, without inference."""

import argparse
from pathlib import Path

import numpy as np

from results.E5 import endpoints

from . import compare

ROOT = Path(__file__).parent / "fig11"
WINDOWS = {"tail": "Cold · final 200 µs", "age": "Cold · 800–998 µs", "warm": "Warm · final 200 µs"}
POWERS = (1, 5, 0.1, 0.5)
SHAPES = ((1.2, -0.15), (1.2, 0.15), (1.8, -0.6), (1.8, 0.6))
METRICS = ("ne_rel", "phi_rel", "ne_skew", "exb_turb")
SERIES = {
    "Gkeyll": ("Gkeyll", "#142e4a"),
    "mse": compare.LABELS[compare.A],
    "relative": compare.LABELS[compare.B],
}
CELLS = np.arange(1, 35)
X = (CELLS + 0.5) / 3 - 4


def observation(z, prefix, metric, j):
    """Keep the frozen density exclusions and distinguish an undefined normalization."""
    labels = list(z["metrics"])
    i = labels.index(metric)
    values = z[prefix + "values"]
    value = values[i, j]
    se = z[prefix + "se"][i, j]
    short, drift = z[prefix + "flags"][i, j]
    gap = ""
    if z[prefix + "invalid"][:2, j].any():
        gap = "density"
    elif metric == "phi_rel" and values[labels.index("Te"), j] <= 0:
        gap = "Te"
    if gap:
        if not (np.isnan(value) and np.isnan(se)):
            raise ValueError("Estimate on blocked support")
        return None, None, None, None, gap
    if not np.isfinite(value) or not ((np.isfinite(se) and se >= 0) or (np.isnan(se) and short)):
        raise ValueError("Invalid estimate or uncertainty")
    return value, None if np.isnan(se) else se, int(short), int(drift), ""


def profiles(case, pair):
    from freerun import startup_metrics as sm

    from results.E5 import physics

    left, right = pair
    physics.combine(pair)  # Match all reference windows, controls, clocks and observed inputs.
    n = len(left["frame"])
    if n < 501 or not np.array_equal(left["frame"], np.arange(n)):
        raise ValueError("Wrong simulation clock")
    for z in pair:
        if (
            str(z["sid"]) != case.sid
            or tuple(z["metrics"]) != sm.METRICS
            or not np.array_equal(z["cells"], CELLS)
        ):
            raise ValueError("Wrong case, field order or radii")
    for window in WINDOWS:
        first = 400 if window == "age" else n - 100
        for metric in METRICS:
            for j, cell in enumerate(CELLS):
                row = {
                    "window": window,
                    "run": case.sid,
                    "power_MW": case.power,
                    "kappa": case.kappa,
                    "delta": case.delta,
                    "first_frame": first,
                    "last_frame": first + 99,
                    "metric": metric,
                    "cell": cell,
                    "x_cm": round(X[j], 6),
                }
                for name, z, tag in (
                    ("Gkeyll", left, "B"),
                    ("mse", left, "C"),
                    ("relative", right, "C"),
                ):
                    obs = observation(z, f"{window}_{tag}_", metric, j)
                    for suffix, value in zip(("", "_se", "_short", "_drift", "_gap"), obs, strict=True):
                        row[name + suffix] = value
                yield row


def export(source, ledger, dest):
    import deep_xl as dx
    from forecast import exports

    from results.E5.startup.endpoint import verify

    cases = exports.cohort("validation")
    verify(source, ledger, cases, config=dx, revision=compare.PIN, check_inputs=compare.check_pair)
    rows = []
    for case in cases:
        pair = []
        for run in compare.LABELS:
            folder = source / run
            terminal = endpoints.read(folder / "selection.json")["terminal"]
            info = endpoints.read(folder / "physics" / (case.sid + ".json"))
            with np.load(folder / "metrics" / (case.sid + ".npz"), allow_pickle=False) as rec:
                z = dict(rec)
            if (
                terminal["step"] != 400_000
                or info["checkpoint_sha256"] != terminal["checkpoint_sha256"]
                or info["sid"] != case.sid
                or info["cold"]["failure"]
                or info["cold"]["steps"] != len(z["frame"]) - 1
            ):
                raise ValueError("Wrong checkpoint or incomplete trajectory")
            for w in WINDOWS:
                window = info["windows"][w]
                first = 400 if w == "age" else len(z["frame"]) - 100
                if window["failure"] or window["steps"] != 100 or window["start"] != first:
                    raise ValueError("Unmatched 200 µs window")
            pair.append(z)
        rows.extend(profiles(case, pair))
    dest.mkdir(exist_ok=True, parents=True)
    endpoints.write(dest / "curves.csv", rows)


def index(rows):
    """Do not let absent rows look like physical gaps or join unrelated simulations."""
    groups, runs, ends = {}, {}, {}
    for r in rows:
        w, power, shape = r["window"], float(r["power_MW"]), (float(r["kappa"]), float(r["delta"]))
        if w not in WINDOWS or power not in POWERS or shape not in SHAPES or r["metric"] not in METRICS:
            raise ValueError("Unexpected figure panel")
        if runs.setdefault((power, shape), r["run"]) != r["run"]:
            raise ValueError("Mixed simulations")
        first, last = int(r["first_frame"]), int(r["last_frame"])
        expected = 499 if w == "age" else ends.setdefault(r["run"], last)
        if first < 1 or last != expected or last - first != 99:
            raise ValueError("Unmatched window")
        groups.setdefault((w, power, shape, r["metric"]), []).append(r)
    if len(set(runs.values())) != 16 or len(groups) != len(WINDOWS) * 16 * len(METRICS):
        raise ValueError("Incomplete figure panel")
    for group in groups.values():
        group.sort(key=lambda r: int(r["cell"]))
        if [int(r["cell"]) for r in group] != CELLS.tolist():
            raise ValueError("Missing or duplicate radial cell")
        np.testing.assert_allclose([float(r["x_cm"]) for r in group], X, atol=5e-7, rtol=0)
    return groups


def series(group, name, scale):
    y = np.array([float(r[name] or "nan") for r in group]) * scale
    se = np.array([float(r[name + "_se"] or "nan") for r in group]) * scale
    missing = np.array([bool(r[name + "_gap"]) for r in group])
    if np.isinf(y).any() or not np.array_equal(missing, np.isnan(y)):
        raise ValueError("Unexplained radial gap")
    show = np.array([r[name + "_short"] == "0" for r in group])
    if np.any(show & (missing | ~np.isfinite(se) | (se < 0))):
        raise ValueError("Invalid uncertainty")
    se[~show] = np.nan
    return y, se


def draw(groups, window, power):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FixedLocator, MaxNLocator, NullLocator, StrMethodFormatter

    from results.E3.fig11_plots import F4

    ink, gray = "#142e4a", "#425974"
    fig, grid = plt.subplots(4, 4, figsize=(15, 11), sharex=True, sharey="row")
    fig.subplots_adjust(left=0.151, right=0.98, top=0.828, bottom=0.134, wspace=0.09, hspace=0.22)
    fig.text(0.032, 0.943, f"Deep XL · Figure 11   /   {power:g} MW", color=ink, size=20, weight="bold")
    fig.text(
        0.032,
        0.904,
        WINDOWS[window] + "   ·   TCV outboard midplane   ·   100 frames per curve",
        color=gray,
        size=12,
    )
    styles = {
        "Gkeyll": {"lw": 2.4},
        "mse": {"lw": 2, "ls": (0, (4, 1.8))},
        "relative": {"lw": 1.85, "marker": "o", "ms": 2.8},
    }
    fig.legend(
        handles=[
            Line2D([], [], label=label, color=color, **styles[k])
            for k, (label, color) in SERIES.items()
        ],
        loc="center right",
        bbox_to_anchor=(0.984, 0.943),
        ncol=3,
        frameon=False,
        handlelength=3.0,
        labelcolor=ink,
        fontsize=12,
    )
    nonlinear = False
    for col, shape in enumerate(SHAPES):
        item = groups[window, power, shape, METRICS[0]][0]
        label = f"κ {shape[0]:.1f}   δ {shape[1]:+.2f}     /     {item['run']}".replace("-", "−")
        grid[0, col].set_title(label, color=ink, fontsize=12, weight="bold", pad=12)
        for i, (metric, ylabel, scale) in enumerate(F4):
            ax = grid[i, col]
            group = groups[window, power, shape, metric]
            ax.grid(axis="y", color="#e0e8ef", lw=0.7)
            ax.axvline(0, color="#62788b", lw=1.1, ls=":")
            ax.axhline(0, color="#b4bfca", lw=0.9)
            for name, (_, color) in SERIES.items():
                y, err = series(group, name, scale)
                valid = np.isfinite(y)
                ax.fill_between(X, y - err, y + err, color=color, alpha=0.115, lw=0)
                ax.plot(X, y, color=color, **styles[name])
                # Broken lines alone hide isolated valid cells, including the outermost radius.
                lone = valid & ~np.r_[False, valid[:-1]] & ~np.r_[valid[1:], False]
                if lone.any():
                    ax.scatter(X[lone], y[lone], s=21, color=color, zorder=5)
                bars = np.isfinite(err)
                single = bars & ~np.r_[False, bars[:-1]] & ~np.r_[bars[1:], False]
                if single.any():
                    ax.vlines(X[single], (y - err)[single], (y + err)[single], color=color, alpha=0.45)
                if not valid.all():
                    ax.scatter(
                        X[~valid],
                        np.full(sum(~valid), -0.035),
                        color=color,
                        s=24,
                        marker="x",
                        lw=1.35,
                        transform=ax.get_xaxis_transform(),
                        clip_on=False,
                    )
                if metric == "phi_rel" and np.any(y > 10000):
                    j = int(np.nanargmax(y))
                    ax.annotate(
                        f"{y[j]:,.0f}%",
                        (X[j], y[j]),
                        xytext=(-8, -3),
                        ha="right",
                        va="top",
                        textcoords="offset points",
                        size=9,
                        color=color,
                    )
            ax.spines[:].set_visible(False)
            ax.set_axisbelow(True)
            ax.set_xticks([-3, 0, 3, 6], labels=["−3", "0", "3", "6"])
            ax.set_xlim(-3.75, 7.75)
            ax.tick_params(length=0, pad=6, colors=gray, labelsize=10)
            ax.tick_params(axis="x", pad=15)
            if col == 0:
                box = ax.get_position()
                fig.text(
                    0.103,
                    box.y0 + box.height / 2,
                    ylabel,
                    fontsize=11,
                    ha="right",
                    va="center",
                    color=ink,
                )
    for i, row in enumerate(grid):
        lo, hi = min(ax.dataLim.y0 for ax in row), max(ax.dataLim.y1 for ax in row)
        if i == 1 and hi > 200:
            # Keep even near-zero Te denominators visible without flattening the other curves.
            nonlinear = True
            row[0].set_yscale("symlog", linthresh=100, linscale=2.2)
            transform = row[0].yaxis.get_transform()
            low, high = transform.transform([lo, hi])
            pad = (high - low) * 0.07
            row[0].set_ylim(transform.inverted().transform([low - pad, high + pad]))
            ticks = [-300, -50, 0, 50, 100, 500, 2000, 10000]
            row[0].yaxis.set_major_locator(FixedLocator([t for t in ticks if lo <= t <= hi]))
            row[0].yaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
            row[0].yaxis.set_minor_locator(NullLocator())
        else:
            row[0].yaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]))
    fig.text(
        0.55,
        0.058,
        "Distance from the separatrix (cm)    ·    Dotted line: separatrix    ·    Scrape-off layer to the right",
        ha="center",
        color=ink,
        size=11,
    )
    note = "Bands: ±1 block jackknife SE where supported.   ×: unavailable radius, not zero.   Drifting windows retained."
    if nonlinear:
        note += "   Potential RMS: log scale beyond ±100%."
    fig.text(0.032, 0.022, note, color=gray, size=10)
    return fig


def plot(dest):
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    groups = index(endpoints.load(dest, "curves"))
    meta = {"CreationDate": None, "ModDate": None, "Title": "Deep XL · Figure 11 radial comparisons"}
    with PdfPages(dest / "fig11.pdf", metadata=meta) as pdf:
        for power in POWERS:
            for window in WINDOWS:
                fig = draw(groups, window, power)
                fig.savefig(dest / f"{window}-{power:g}MW.png", dpi=150)
                pdf.savefig(fig)
                plt.close(fig)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source", nargs=2, type=Path, metavar=("EVIDENCE", "LEDGER"))
    cli.add_argument("--dest", type=Path, default=ROOT)
    args = cli.parse_args()
    if args.source:
        export(*args.source, args.dest)
    plot(args.dest)
