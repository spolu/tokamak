"""Draw E3 comparisons from public aggregate tables only."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

D = Path(__file__).parent / "fidelity"
INK, GRAY, LINE = "#132f46", "#405a70", "#d9e3eb"
BLUE, RED, TEAL = "#00679e", "#b24111", "#00786e"
XL, SHORT = "faft-zero-xl-1m", "faft-zero-xl-400k"
MODELS = {
    "axial-s-200k": "Axial S",
    "axial-m-200k": "Axial M",
    "axial-l-200k": "Axial L",
    "local-200k": "Local",
    "fno-200k": "FNO",
    "afno-200k": "AFNO",
    "faft-200k": "FAFT shifted",
    "faft-zero-200k": "FAFT zero M",
    **{
        f"faft-zero-{s}-{n}": f"FAFT zero {s.upper()} · {n}"
        for n in ("400k", "1m")
        for s in ("m", "l", "xl")
    },
}
LABELS = [s.replace("1m", "1M") for s in MODELS.values()]
RATIO = LinearSegmentedColormap.from_list("ratio", [BLUE, "#f6f9fa", RED])


def rows(name):
    with (D / (name + ".csv")).open() as f:
        return [r for r in csv.DictReader(f) if r.get("group", "all") == "all"]


def page(title, note, *, size=(12, 6.7)):
    fig = plt.figure(figsize=size)
    fig.text(0.026, 0.928, title, size=18, weight="bold")
    fig.text(0.026, 0.868, note, size=11, color=GRAY)
    return fig


def finish(fig, name, footer):
    fig.text(0.026, 0.032, footer, color=GRAY, size=10)
    fig.savefig(D / (name + ".png"), dpi=155)
    plt.close(fig)


def matrix(ax, values, names, columns, *, cmap, norm, fmt, split=(7.5, 10.5)):
    data = np.array(values, dtype=float)
    ax.imshow(data, cmap=cmap, norm=norm, aspect="auto")
    ax.set_xticks(range(len(columns)), columns)
    ax.set_yticks(range(len(names)), names)
    ax.xaxis.tick_top()
    ax.tick_params(length=0, pad=6, labelsize=10)
    ax.spines[:].set_visible(False)
    ax.set_facecolor("#e5e9ed")
    for i in split:
        ax.axhline(i, color="white", lw=2.5)
    for (i, j), v in np.ndenumerate(data):
        rgb = cmap(norm(v))[:3]
        dark = np.dot(rgb, [0.299, 0.587, 0.114]) < 0.52
        text = fmt(v) if np.isfinite(v) else "—"
        ax.text(
            j,
            i,
            text,
            color=("white" if dark else INK) if np.isfinite(v) else GRAY,
            ha="center",
            va="center",
            fontsize=9.6,
            weight="bold" if names[i].endswith("XL · 1M") else "normal",
        )


def forecast():
    table = rows("crossings")
    field = list(dict.fromkeys(r["field"] for r in table))
    assert len(field) == 9 and field[2] == "elc_M1" and field[-1] == "phi"
    lookup = {(r["checkpoint"], r["field"]): r for r in table}
    values = [[float(lookup[XL, f]["gkeyll_median_us"]) for f in field]]
    values.extend([float(lookup[m, f]["median_us"]) for f in field] for m in MODELS)
    fig = page(
        "How long does each field track the archived fluctuations?",
        "Median first lead below 0.5 correlation, in µs. Darker cells mean a later crossing. All 16 runs contribute.",
    )
    ax = fig.add_axes([0.16, 0.116, 0.815, 0.663])
    labels = ["e M0", "i M0", "e M1", "i M1", "e M2∥", "i M2∥", "e M2⊥", "i M2⊥", "Potential"]
    matrix(
        ax,
        values,
        ["Gkeyll vs start", *LABELS],
        labels,
        cmap=plt.cm.Blues,
        norm=plt.Normalize(0, 32),
        fmt=lambda x: f"{x:g}",
        split=(0.5, 8.5, 11.5),
    )
    finish(
        fig,
        "horizon",
        "First row: Gkeyll vs its own initial frame, not restart error. Other rows: forecast vs Gkeyll at the same time. Unlabeled budgets: 200k.",
    )


def validity():
    fig = page(
        "A better short forecast does not guarantee positive temperatures",
        "Left: runs exceeding each whole-grid limit, out of 16. Right: nonpositive electron parallel temperatures at positive density.",
        size=(13.5, 7.2),
    )
    ax = fig.add_axes([0.145, 0.122, 0.382, 0.646])
    with (D / "validity.csv").open() as stream:
        records = list(csv.DictReader(stream))
    keys = ("ne", "ni", "Tpar_e", "Tpar_i", "Tperp_e", "Tperp_i")
    values = [
        [sum(int(r["grid_fail_" + k]) for r in records if r["checkpoint"] == m) for k in keys]
        for m in MODELS
    ]
    matrix(
        ax,
        values,
        LABELS,
        ["nₑ", "nᵢ", "T∥ e", "T∥ i", "T⊥ e", "T⊥ i"],
        cmap=plt.cm.Oranges,
        norm=plt.Normalize(0, 19),
        fmt=lambda x: f"{x:.0f}",
    )
    ax = fig.add_axes([0.61, 0.192, 0.362, 0.575])
    axis(ax)
    raw = rows("invalid_support") + rows("gkeyll_support")
    for m, c, label in [
        (XL, RED, "FAFT zero XL · 1M"),
        (SHORT, BLUE, "FAFT zero XL · 400k"),
        ("gkeyll-B", TEAL, "Gkeyll B"),
    ]:
        data = [r for r in raw if r["axis"] == "cell" and r["checkpoint"] == m]
        assert [int(r["index"]) for r in data] == list(range(36))
        y = np.array([int(r["Tpar_e"]) for r in data]) * 100 / (16 * 100 * 24 * 16)
        ax.plot(range(36), y, color=c, label=label, lw=2, marker="o", markersize=3)
    ax.axvline(11.5, color=GRAY, lw=1, ls="--")
    ax.set(
        xlim=(-0.5, 35.5),
        xticks=[0, 5, 11, 17, 23, 29, 35],
        xlabel="Radial cell   ·   outer boundary at 35",
    )
    ax.set_yscale("symlog", linthresh=0.00017, linscale=0.55)
    ax.set_ylim(-0.000025, 65)
    ax.set_yticks([0, 0.001, 0.01, 0.1, 1, 10], ["0", "0.001%", "0.01%", "0.1%", "1%", "10%"])
    ax.text(17, 15, "SOL →", color=GRAY)
    ax.legend(
        loc="upper left", fontsize=9.5, frameon=True, facecolor="white", edgecolor="none", framealpha=1
    )
    ax.set_title("Fraction by radius · all 16 runs", pad=15, loc="left", weight="bold")
    finish(
        fig,
        "stability",
        "Failure counts overlap. A nonpositive density counts once, not again as a temperature. The radial axis uses all 36 cells. Unlabeled budgets: 200k.",
    )


def axis(ax):
    ax.set_axisbelow(True)
    ax.grid(color=LINE, lw=0.65)
    ax.spines[:].set_visible(False)
    ax.tick_params(which="both", length=0, pad=6, colors=GRAY)


def boundaries():
    fig = page(
        "Where do the spatial mixers make errors?",
        "Mean standardized squared error across nine fields and 16 runs. Compare both radial ends on the same grid.",
        size=(12, 5.7),
    )
    data = rows("radial")
    models = [
        ("axial-m-200k", GRAY, "-"),
        ("local-200k", "#897048", "--"),
        ("afno-200k", "#8356ab", ":"),
        ("fno-200k", RED, "-"),
        ("faft-zero-200k", TEAL, "--"),
        (XL, BLUE, "-"),
    ]
    for j, t in enumerate((2, 8, 128)):
        ax = fig.add_axes([0.068 + j * 0.319, 0.205, 0.27, 0.478])
        axis(ax)
        for name, c, style in models:
            y = [float(r["mean9"]) for r in data if r["checkpoint"] == name and int(r["lead_us"]) == t]
            assert len(y) == 36
            ax.plot(
                range(36),
                y,
                style,
                lw=2.1 if name in (XL, "fno-200k") else 1.65,
                color=c,
                label=LABELS[list(MODELS).index(name)],
            )
        ax.axvline(11.5, color=GRAY, ls="--", lw=0.8)
        ax.set(
            yscale="log",
            xticks=[0, 5, 11, 17, 23, 29, 35],
            xlim=(0, 35),
            ylim=(2e-5, 10),
            xlabel="Radial cell",
        )
        ax.set_title(f"+{t} µs", loc="left", weight="bold")
    fig.legend(
        *ax.get_legend_handles_labels(),
        loc="upper left",
        bbox_to_anchor=(0.018, 0.84),
        ncols=6,
        frameon=False,
        fontsize=10,
    )
    finish(
        fig,
        "boundaries",
        "Dashed vertical: separatrix. Unlabeled budgets: 200k. Error magnitude reflects local field amplitude as well as forecast accuracy.",
    )


def ratios():
    names = ["gkeyll-A", *MODELS]
    for flux in (False, True):
        if flux:
            title = "How large are transport errors relative to Gkeyll window changes?"
            subtitle = "Median absolute discrepancy divided by the median A–B discrepancy. Blue: below 1×. Orange: above 1×. Not an eligibility test."
            table = {(r["checkpoint"], r["site"], r["metric"]): r["ratio"] for r in rows("physics")}
            columns = [
                (s, k) for s in ("edge", "separatrix", "SOL") for k in ("Gammae", "Gammai", "Qe", "Qi")
            ]
            ticks = ["Γₑ", "Γᵢ", "Qₑ", "Qᵢ"] * 3
            groups = ("Edge", "Separatrix", "SOL")
        else:
            title = "Small-scale power can be too weak in one field and too strong in another"
            subtitle = "Median ratio of full-grid binormal band power to Gkeyll B. Blue: too little. Orange: too much. 1× means equal power."
            table = {(r["checkpoint"], r["field"], r["modes"]): r["median"] for r in rows("modes")}
            columns = [(f, k) for f in ("elc_M0", "elc_M1", "phi") for k in ("1-4", "5-8", "9-12")]
            ticks = ["1–4", "5–8", "9–12"] * 3
            groups = ("Electron density", "Electron M1", "Potential")
        fig = page(title, subtitle, size=(13.2, 7.4))
        ax = fig.add_axes([0.148, 0.111, 0.832, 0.613])
        n = len(columns) // 3
        vals = np.array([[float(table[m, *k] or "nan") for k in columns] for m in names])
        matrix(
            ax,
            np.log2(vals),
            ["Gkeyll A", *LABELS],
            ticks,
            cmap=RATIO,
            norm=TwoSlopeNorm(0, -2, 2),
            fmt=lambda x: f"{2**x:.2f}",
            split=(0.5, 8.5, 11.5),
        )
        for i, label in enumerate(groups):
            ax.text(
                (i + 0.5) / 3, 1.091, label, transform=ax.transAxes, ha="center", weight="bold", size=12
            )
            if i:
                ax.axvline(i * n - 0.5, color="white", lw=3)
        suffix = (
            "Dashes: incomplete physical support, no subset score."
            if flux
            else "Mode 12 is Nyquist. Direct field power, not drift kinetic energy."
        )
        finish(
            fig,
            "transport" if flux else "modes",
            suffix + " Unlabeled budgets: 200k. Colors saturate outside 0.25–4×.",
        )


def draw():
    plt.rcParams.update(
        {"text.color": INK, "axes.labelcolor": GRAY, "axes.titlecolor": INK, "font.size": 10.5}
    )
    forecast()
    validity()
    boundaries()
    ratios()


if __name__ == "__main__":
    draw()
