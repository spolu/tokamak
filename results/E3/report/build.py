# /// script
# requires-python = ">=3.12"
# dependencies = ["matplotlib==3.11.2", "numpy==2.5.5", "typst==0.14.2"]
# ///
"""Build the review PDF from aggregate CSV files only: uv run --no-project build.py."""

import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib as mpl
import numpy as np
import typst

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

HERE = Path(__file__).resolve().parent
E3 = HERE.parent
BLUE, AMBER, INK, SLATE, LIGHT = "#006397", "#c74d11", "#122d42", "#435e70", "#d2dee5"
SITES = ("edge", "separatrix", "SOL")
SHAPES = ((1.2, -0.15), (1.2, 0.15), (1.8, -0.60), (1.8, 0.60))
POWERS = (0.1, 0.5, 1, 5)
PANEL = ("ne_skew", "exb_skew", "exb_turb", "Qe")


def rows(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def geometry(row):
    return float(row["kappa"]), float(row["delta"])


def label(k, d):
    return f"κ {k:.1f}   δ {d:+.2f}".replace("-", "−")


def paired(records, keys, ids):
    fields = {(r["run"], r["site"], r["window"], r["metric"]): float(r["value"]) for r in records}
    if len(fields) != len(records) or len(fields) != 16 * 3 * 3 * len(keys):
        raise ValueError("Missing or duplicate paired observation")
    return {
        k: np.array([[[fields[i, s, w, k] for i in ids] for s in SITES] for w in "ABC"]) for k in keys
    }


def ratio(values):
    _, b, c = values
    if np.any(b <= 0) or np.any(c <= 0):
        raise ValueError("Require positive samples for geometric ratios")
    return c / b


def decomposition(values, keys):
    # Compute in individual runs first, then use an aggregation which preserves products.
    raw = np.stack([ratio(values[k]) for k in keys])
    np.testing.assert_allclose(raw[:3].prod(axis=0), raw[3], rtol=4e-9, atol=0)
    factors = np.exp(np.mean(np.log(raw), axis=2))
    np.testing.assert_allclose(factors[:3].prod(axis=0), factors[3], rtol=4e-9, atol=0)
    return [[f"{v:.3f}" for v in group] for group in factors.T]


def profiles(radial, ids):
    """Score paired radial profiles within each run, never the pooled median curves."""
    fields = {(r["metric"], r["window"], r["run"], int(r["cell"])): float(r["value"]) for r in radial}
    coords = {(int(r["cell"]), float(r["x_cm"])) for r in radial}
    if len(fields) != len(radial) or sorted(j for j, _ in coords) != list(range(1, 35)):
        raise ValueError("Missing, duplicate or unaligned radial samples")
    x = np.array([v for _, v in sorted(coords)])
    keys = (
        "ne",
        "Te",
        "Ti",
        "ne_rel",
        "phi_rel",
        "ne_skew",
        "exb_corr",
        "exb_turb",
        "exb_skew",
        "Qe",
        "Qi",
    )
    curves = {}
    scores = []
    for key in keys:
        a, b, c = np.array([[[fields[key, w, i, j] for j in range(1, 35)] for i in ids] for w in "ABC"])
        curves[key] = (b, c)
        corr, err = [], []
        for p in (a, c):
            r = np.array([np.corrcoef(u, v)[0, 1] for u, v in zip(p, b, strict=True)])
            relative = np.abs(p - b).sum(axis=1) / np.abs(b).sum(axis=1)
            if not np.isfinite([r, relative]).all():
                raise ValueError("Undefined radial statistic")
            corr.append(f"{np.median(r):.4f}")
            err.append(f"{np.median(relative):.1%}")
        scores.append(corr + err)
    if scores[7][1] != "0.9600" or scores[9][1] != "0.9572":
        raise ValueError("Review headline profile correlations")
    b, c = curves["exb_turb"]
    if np.sum(b < 0) != 16 or np.sum((b < 0) & (c < 0)) != 15:
        raise ValueError("Review inward transport counts")
    return scores, x, curves


def measurements():
    radial, validity = [], []
    for power in POWERS:
        folder = E3 if power == 1 else E3 / "profiles" / f"{power:g}MW"
        for table, dest in [("fig11.csv", radial), ("fig11-validity.csv", validity)]:
            dest.extend(r for r in rows(folder / table) if float(r["power_MW"]) == power)
    cases = {(geometry(r), float(r["power_MW"])): r["run"] for r in radial}
    ids = [cases[shape, power] for shape in SHAPES for power in POWERS]
    if len(set(ids)) != 16 or len(radial) != 16 * 34 * 3 * 15:
        raise ValueError("Expected four shapes at each of four powers")
    data = paired([r for r in radial if r["site"]], {r["metric"] for r in radial}, ids)
    data["ne_rms"] = data["ne_rel"] * data["ne"]
    keys = ("Te_rms_eV", "Gammae_rms_m-2_s-1", "Te_Gammae_corr", "Qe_W_m-2")
    heat = paired(
        [dict(r, metric=k, value=r[k]) for r in rows(HERE / "heat.csv") for k in keys], keys, ids
    )
    np.testing.assert_allclose(heat[keys[-1]], data["Qe"], rtol=1e-9, atol=0)
    np.testing.assert_allclose(
        1.5 * 1.602176487e-19 * heat[keys[0]] * heat[keys[1]] * heat[keys[2]],
        data["Qe"],
        rtol=3e-9,
        atol=0,
    )
    np.testing.assert_allclose(
        data["ne_rms"] * data["vr_rms"] * data["exb_corr"], data["exb_turb"], rtol=3e-9, atol=0
    )
    result = {
        "particles": decomposition(data, ("ne_rms", "vr_rms", "exb_corr", "exb_turb")),
        "heat": decomposition(heat, keys),
    }
    signs = []
    for key in (*PANEL, "Qi"):
        sub = [r for r in radial if r["metric"] == key]
        lookup = {(r["window"], r["run"], int(r["cell"])): float(r["value"]) for r in sub}
        a, b, c = np.sign([[lookup[w, i, j] for i in ids for j in range(1, 35)] for w in "ABC"])
        signs.append([int(sum(b > 0)), int(sum(a == b)), int(sum(c == b))])
    result["signs"] = signs
    comparison = []
    for k, scale in zip(PANEL, (1, 1, 1e-20, 1e-3), strict=True):
        a, b, c = data[k] * scale
        table = []
        for j in range(3):
            stats = [b[j], c[j], abs(a[j] - b[j]), abs(c[j] - b[j])]
            table.append(
                [*(f"{np.median(x):.3g}".replace("-", "−") for x in stats), f"{sum(c[j] < b[j])}/16"]
            )
        comparison.append(table)
    result["comparison"] = comparison
    contrasts = rows(E3 / "shaping.csv")
    shapes = []
    for k, scale in [
        ("ne", 1e-18),
        ("Te", 1),
        ("Ti", 1),
        ("ne_skew", 1),
        ("exb_turb", 1e-20),
        ("exb_skew", 1),
        ("Qe", 1e-3),
    ]:
        group = [r for r in contrasts if r["site"] and r["metric"] == k]
        if len(group) != 24:
            raise ValueError("Incomplete shape contrasts")
        b, inp, a, c = np.array([[float(r[w]) for r in group] for w in ("B", "input4", "A", "C")])
        shapes.append(
            [
                *(f"{scale * np.median(abs(x - b)):.3g}" for x in (0, inp, a, c)),
                f"{sum(np.sign(c) == np.sign(b))}/24",
            ]
        )
    result["shapes"] = shapes
    # Fail on drift in the headline numbers carried in the narrative.
    for k, j, expected in [("exb_turb", 1, 0.771), ("Qe", 1, 0.710), ("ne_skew", 2, 0.579)]:
        r = ratio(data[k][:, j])
        np.testing.assert_allclose(np.median(r), expected, atol=0.0005)
        if np.sum(r < 1) != 15:
            raise ValueError("Changed directional bias")
    np.testing.assert_array_equal(np.flatnonzero(ratio(data["exb_turb"])[1] > 1), [15])
    np.testing.assert_array_equal(np.flatnonzero(ratio(data["Qe"])[1] > 1), [15])
    for w, expected in [("B", [0, 0, 0, 7, 0, 0]), ("C", [0, 0, 207, 1185, 315, 0])]:
        counts = [
            [int(r[k]) for k in ("ne", "ni", "Tpar_e", "Tpar_i", "Tperp_e", "Tperp_i")]
            for r in validity
            if r["window"] == w
        ]
        np.testing.assert_array_equal(np.sum(counts, axis=0), expected)
    result["profiles"], x, curves = profiles(radial, ids)
    return result, data, radial, contrasts, x, curves


def axis(ax):
    ax.spines[["right", "top"]].set_visible(False)
    ax.spines[["bottom", "left"]].set_color(LIGHT)
    ax.tick_params(length=0, pad=3, colors=SLATE)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#e0e8ed", lw=0.55)


def save(fig, path):
    fig.savefig(path, format="svg", metadata={"Date": None})
    plt.close(fig)


def overview(x, profiles, path):
    fig, grid = plt.subplots(1, 3, figsize=(7, 2.71))
    fig.subplots_adjust(left=0.07, right=0.99, top=0.752, bottom=0.19, wspace=0.27)
    for ax, (key, title, scale) in zip(
        grid,
        [
            ("ne_skew", "Density skewness", 1),
            ("exb_turb", "Particle flux  ·  10²⁰ m⁻² s⁻¹", 1e-20),
            ("Qe", "Electron heat  ·  kW m⁻²", 1e-3),
        ],
        strict=True,
    ):
        axis(ax)
        ax.set_title(title, fontsize=8.6, weight="bold", pad=7)
        ax.set(xticks=[-3, 0, 3, 6], xlim=(-3.7, 7.7))
        ax.yaxis.set_major_locator(MaxNLocator(5, steps=[1, 2, 2.5, 5, 10]))
        ax.axvline(0, color=SLATE, ls=(0, (2, 2)), lw=0.75)
        ax.axhline(0, color="#9baeba", lw=0.6)
        for a, color, ls, name in zip(
            profiles[key], (BLUE, AMBER), ("-", (0, (3, 1.4))), ("Gkeyll", "FAFT"), strict=True
        ):
            lo, mid, hi = np.quantile(a * scale, [0.25, 0.5, 0.75], axis=0)
            ax.fill_between(x, lo, hi, color=color, alpha=0.15, lw=0)
            ax.plot(x, mid, color=color, ls=ls, label=name, lw=1.8)
    fig.legend(
        *grid[0].get_legend_handles_labels(),
        loc="upper left",
        bbox_to_anchor=(0, 1.018),
        frameon=False,
        ncol=2,
    )
    fig.text(0.99, 0.942, "16 runs   /   median and middle 50%", ha="right", color=SLATE)
    fig.text(
        0.53,
        0.024,
        "Radial distance from the separatrix (cm)  ·  scrape-off layer to the right",
        ha="center",
        color=SLATE,
    )
    save(fig, path)


def headline(data, path):
    fig, grid = plt.subplots(1, 4, figsize=(7, 2.38), sharey=True)
    fig.subplots_adjust(left=0.077, right=0.99, top=0.749, bottom=0.21, wspace=0.115)
    for j, ax in enumerate(grid):
        axis(ax)
        ax.set_title(label(*SHAPES[j]), fontsize=8.5, weight="bold", pad=6)
        ax.set(
            ylim=(0.25, 1.53),
            xlim=(-0.48, 3.48),
            xticks=range(4),
            xticklabels=[f"{p:g}" for p in POWERS],
            yticks=[0.4, 0.7, 1, 1.3],
        )
        ax.axhline(1, color=INK, lw=0.9, zorder=1)
        for key, color, sym, shift in [("exb_turb", BLUE, "o", -0.1), ("Qe", AMBER, "D", 0.1)]:
            x = np.arange(4) + shift
            y = ratio(data[key])[1].reshape(4, 4)[j]
            ax.vlines(x, 1, y, color=color, lw=1, alpha=0.52)
            ax.scatter(x, y, s=23, marker=sym, c=color, edgecolor="white", lw=0.4, zorder=3)
    fig.text(0.078, 0.945, "FAFT / Gkeyll", color=INK, fontsize=9, weight="bold")
    fig.legend(
        handles=[
            Line2D([], [], marker=m, ls="none", color=c, label=l, ms=5)
            for m, c, l in [("o", BLUE, "Turbulent particle flux"), ("D", AMBER, "Electron heat flux")]
        ],
        loc="upper right",
        frameon=False,
        bbox_to_anchor=(1, 1.023),
        ncol=2,
        handletextpad=0.1,
        columnspacing=1.6,
    )
    fig.text(
        0.54, 0.022, "Heating power (MW)  ·  horizontal line = equal flux", ha="center", color=SLATE
    )
    save(fig, path)


def curves(records, specs, path, *, shape=False):
    groups = [(1.2, 0.15), (1.8, 0.60)] if shape else SHAPES
    fig, grid = plt.subplots(
        len(specs), len(groups), figsize=(7, 1.09 * len(specs) + 0.86), sharex=True, sharey="row"
    )
    fig.subplots_adjust(
        left=0.18,
        right=0.99,
        bottom=0.105 if len(specs) == 4 else 0.135,
        top=0.875 if len(specs) == 4 else 0.83,
        hspace=0.22,
        wspace=0.14,
    )
    styles = [("B", BLUE, "-", "Gkeyll"), ("C", AMBER, (0, (3, 1.4)), "FAFT")]
    if shape:
        styles.append(("input4", SLATE, (0, (1, 1.6)), "Four input frames"))
    fig.legend(
        handles=[Line2D([], [], color=c, ls=ls, lw=1.6, label=l) for _, c, ls, l in styles],
        loc="upper left",
        bbox_to_anchor=(0, 1.022),
        ncol=len(styles),
        frameon=False,
        handlelength=2.2,
        handletextpad=0.5,
        columnspacing=1.5,
    )
    fig.text(
        0.99,
        0.967 if len(specs) == 4 else 0.955,
        "1 MW   /   vertical rule = separatrix",
        color=SLATE,
        ha="right",
        fontsize=8,
    )
    for j, (k, d) in enumerate(groups):
        g = [
            r
            for r in records
            if float(r["power_MW"]) == 1
            and float(r["kappa"]) == k
            and float(r["abs_delta" if shape else "delta"]) == d
        ]
        grid[0, j].set_title(
            label(k, d).replace("+", "±") if shape else label(k, d), fontsize=8.6, weight="bold", pad=6
        )
        for i, (key, title, factor) in enumerate(specs):
            ax = grid[i, j]
            axis(ax)
            if not j:
                ax.set_ylabel(
                    title, rotation=0, ha="right", va="center", fontsize=8.1, linespacing=1.35
                )
            ax.axvline(0, color="#8aa0ad", ls=(0, (2.3, 1.8)), lw=0.8)
            for w, c, ls, _ in styles:
                p = sorted(
                    [r for r in g if r["metric"] == key and (shape or r["window"] == w)],
                    key=lambda r: int(r["cell"]),
                )
                if [int(r["cell"]) for r in p] != list(range(1, 35)):
                    raise ValueError("Radial coverage")
                x = np.array([float(r["x_cm"]) for r in p])
                y = factor * np.array([float(r[w if shape else "value"]) for r in p])
                if not shape:
                    e = factor * np.array([float(r["block_se"] or "nan") for r in p])
                    ax.fill_between(x, y - e, y + e, color=c, lw=0, alpha=0.15)
                ax.plot(x, y, color=c, lw=1.42 if w != "input4" else 1.15, ls=ls)
            ax.set(xticks=[-3, 0, 3, 6], xlim=(-3.7, 7.7))
            ax.yaxis.set_major_locator(MaxNLocator(4, steps=[1, 2, 2.5, 5, 10]))
    for group in grid:
        if group[0].get_ylim()[0] < 0:
            for ax in group:
                ax.axhline(0, color="#94aab6", lw=0.55, zorder=0.8)
    fig.text(
        0.585,
        0.014,
        "Radial distance from the separatrix (cm)  ·  SOL to the right",
        color=SLATE,
        ha="center",
        fontsize=8.2,
    )
    save(fig, path)


def factors(data, path):
    fig, ax = plt.subplots(figsize=(7, 2.18))
    fig.subplots_adjust(left=0.29, right=0.968, top=0.846, bottom=0.19)
    axis(ax)
    ax.grid(False)
    ax.grid(axis="x", color="#e0e8ed", lw=0.6)
    ax.axvline(1, color=INK, lw=0.95)
    ax.spines[["left", "bottom"]].set_visible(False)
    for y, k in enumerate(("ne_rms", "vr_rms", "exb_corr", "exb_turb")):
        xs = ratio(data[k])[1]
        mean = np.exp(np.log(xs).mean())
        levels = []
        for x in sorted(xs):
            level = next(
                z
                for z in [0, 0.16, -0.16, 0.32, -0.32, 0.48, -0.48]
                if all(abs(prev - x) > 0.021 or z != v for prev, v in levels)
            )
            levels.append((x, level))
        ax.scatter(
            *zip(*[(x, y + l) for x, l in levels], strict=True),
            s=18,
            facecolor="white",
            edgecolor=BLUE,
            lw=0.9,
        )
        ax.scatter([mean], [y], s=56, marker="D", color=AMBER, edgecolor="white", lw=0.75, zorder=4)
    ax.set(
        xlim=(0.35, 1.5),
        ylim=(3.47, -0.5),
        xticks=np.arange(0.4, 1.5, 0.2),
        yticks=range(4),
        yticklabels=[
            "Density RMS",
            "Radial velocity RMS",
            "Density–velocity corr.",
            "Turbulent particle flux",
        ],
    )
    ax.tick_params(axis="y", labelsize=9, pad=10)
    fig.text(
        0.01, 0.932, "Separatrix  /  FAFT relative to Gkeyll", fontsize=9, weight="bold", color=INK
    )
    fig.legend(
        handles=[
            Line2D([], [], marker="o", ms=4.5, mfc="white", mec=BLUE, ls="none", label="One run"),
            Line2D([], [], marker="D", ms=5, mfc=AMBER, mec="white", ls="none", label="Geometric mean"),
        ],
        loc="upper right",
        bbox_to_anchor=(1, 1.02),
        ncol=2,
        frameon=False,
        handletextpad=0.15,
        columnspacing=1,
    )
    fig.text(0.62, 0.014, "Ratio within each run  ·  1 = agreement", color=SLATE, ha="center")
    save(fig, path)


def memory(path):
    table = rows(E3 / "restart-forecast.csv")
    fig, ax = plt.subplots(figsize=(7, 2.08))
    fig.subplots_adjust(left=0.08, right=0.985, top=0.792, bottom=0.25)
    axis(ax)
    for key, c, ls, label_text in [
        ("d0", BLUE, "-", "Gkeyll kinetic restart"),
        ("faft-zero-xl-1m", AMBER, (0, (4, 2)), "FAFT"),
    ]:
        vals = np.array(
            [
                [float(r["rho"]) for r in table if r["trajectory"] == key and r["state"] == s]
                for s in ("low", "high")
            ]
        )
        x = np.arange(2, 33, 2)
        ax.fill_between(x, vals.min(axis=0), vals.max(axis=0), color=c, alpha=0.14, lw=0)
        ax.plot(
            x, vals.mean(axis=0), color=c, lw=1.6, label=label_text, ls=ls, marker="o", markersize=3
        )
    ax.set(
        xlim=(1.65, 32.35),
        ylim=(-0.14, 1.08),
        xticks=[2, 4, 8, 12, 16, 20, 24, 28, 32],
        yticks=[0, 0.5, 1],
    )
    ax.axhline(0, color=SLATE, lw=0.65)
    fig.text(0.08, 0.932, "Fluctuation correlation with the archive", weight="bold", fontsize=9)
    fig.legend(
        loc="upper right",
        bbox_to_anchor=(1, 1.02),
        ncol=2,
        frameon=False,
        handletextpad=0.5,
        columnspacing=1.4,
    )
    fig.text(0.53, 0.018, "Lead time (µs)   ·   two matched starts at 0.5 MW", ha="center", color=SLATE)
    save(fig, path)


def build():
    mpl.rcParams.update(
        {
            "text.color": INK,
            "font.size": 8.3,
            "axes.labelcolor": INK,
            "axes.titlecolor": INK,
            "svg.hashsalt": "tcv-review",
            "svg.fonttype": "path",
        }
    )
    result, data, radial, shape, x, profile_curves = measurements()
    with TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        (tmp / "values.json").write_text(json.dumps(result, allow_nan=False))
        overview(x, profile_curves, tmp / "overview.svg")
        headline(data, tmp / "ratios.svg")
        curves(
            radial,
            [
                ("ne", "Density\n10¹⁸ m⁻³", 1e-18),
                ("Te", "Electron T\neV", 1),
                ("Ti", "Ion T\neV", 1),
            ],
            tmp / "means.svg",
        )
        curves(
            radial,
            [
                ("ne_rel", "Density RMS\n% of mean", 100),
                ("phi_rel", "Potential RMS\n% of ⟨Tₑ⟩ / e", 100),
                ("ne_skew", "Density\nskewness", 1),
                ("exb_turb", "Turbulent flux\n10²⁰ m⁻² s⁻¹", 1e-20),
            ],
            tmp / "turbulence.svg",
        )
        factors(data, tmp / "factors.svg")
        curves(
            radial,
            [
                ("exb_skew", "Flux\nskewness", 1),
                ("Qe", "Electron heat\nkW m⁻²", 1e-3),
                ("Qi", "Ion heat\nkW m⁻²", 1e-3),
            ],
            tmp / "heat.svg",
        )
        curves(
            shape,
            [
                ("ne", "Δ density\n10¹⁸ m⁻³", 1e-18),
                ("Te", "Δ electron T\neV", 1),
                ("exb_turb", "Δ particle flux\n10²⁰ m⁻² s⁻¹", 1e-20),
            ],
            tmp / "shape.svg",
            shape=True,
        )
        memory(tmp / "memory.svg")
        src = tmp / "note.typ"
        src.write_bytes((HERE / "note.typ").read_bytes())
        pdf, warnings = typst.compile_with_warnings(
            src, ignore_system_fonts=True, font_paths=[str(Path(mpl.get_data_path()) / "fonts/ttf")]
        )
        if warnings:
            raise ValueError([str(w) for w in warnings])
        (HERE / "FAFT-TCV.pdf").write_bytes(pdf)
        print(
            "Validated all three locations, both flux identities, all 16 runs and 544 radial samples.",
            len(pdf),
            "bytes",
        )


if __name__ == "__main__":
    build()
