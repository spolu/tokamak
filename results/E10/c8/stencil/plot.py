"""Public-only figures for the B2.H11 stencil experiment."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

HERE = Path(__file__).parent
TEAL, RUST, PURPLE = "#007b7f", "#bc4e18", "#7153a5"
INK, GRAY, LINE = "#152e46", "#50677a", "#dae6eb"


def load(name):
    with (HERE / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


def panel(fig, rect):
    ax = fig.add_axes(rect)
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, pad=5, colors=GRAY, labelsize=10)
    return ax


def title(fig, text, note):
    fig.text(0.028, 0.94, text, color=INK, size=19, weight="bold")
    fig.text(0.028, 0.89, note, color=GRAY, size=11)


def heading(fig, x, y, text, subtitle):
    fig.text(x, y, text, color=INK, size=12.8, weight="bold")
    fig.text(x, y - 0.04, subtitle, color=GRAY, size=10.4)


def save(fig, name, note):
    fig.text(0.028, 0.024, note, color=GRAY, size=10)
    fig.savefig(HERE / (name + ".png"), dpi=165, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)


def rules():
    fig = plt.figure(figsize=(14, 8.5))
    title(
        fig,
        "One temporal head mainly retrieves the previous token",
        "FAFT XL C8   /   Block 2, head 11   /   16 validation simulations   /   Every other head stays intact",
    )
    heading(
        fig,
        0.028,
        0.811,
        "A    How much of the head’s effect returns?",
        "Median joint forecast recovery at +2 µs · newest query only",
    )
    measured = {r["rule"]: r for r in load("replacements")}
    specs = [
        ("delta1", "Last field increment", GRAY),
        ("delta7_drift", "7 increments + E×B drift", GRAY),
        ("half", "50/50 in learned values", PURPLE),
        ("mean", "Mean attention weights", PURPLE),
        ("isolated1", "Single-frame value filter", PURPLE),
        ("lag1", "One fixed coefficient", TEAL),
        ("lag7", "Seven fixed coefficients", TEAL),
        ("two_tokens", "Two-token gate", RUST),
    ]
    ax = panel(fig, [0.205, 0.395, 0.265, 0.334])
    ax.set_xlim(0, 122)
    ax.set_ylim(len(specs) - 0.45, -0.55)
    ax.set_yticks(range(len(specs)), [l for _, l, _ in specs])
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    ax.grid(axis="x", color=LINE)
    for i, (k, _, color) in enumerate(specs):
        x = 100 * float(measured[k]["joint"])
        ax.barh(i, x, height=0.63, color=color)
        ax.text(x + 2, i, f"{x:.1f}", color=INK, va="center", size=10)
    heading(
        fig,
        0.527,
        0.811,
        "B    A fixed coefficient misses some cases",
        "Joint recovery across runs · minimum, median and maximum",
    )
    ax = panel(fig, [0.638, 0.395, 0.321, 0.334])
    ax.set_ylim(3.55, -0.55)
    ax.set_xlim(-19, 105)
    ax.set_yticks(
        range(4), ["One coefficient", "Seven coefficients", "Two-token gate", "Shifted weights"]
    )
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    ax.grid(axis="x", color=LINE)
    ax.axvline(0, color=GRAY, lw=0.9)
    for i, (k, c) in enumerate(
        [("lag1", TEAL), ("lag7", TEAL), ("two_tokens", RUST), ("shifted", PURPLE)]
    ):
        lo, v, hi = [100 * float(measured[k][a]) for a in ("joint_lo", "joint", "joint_hi")]
        ax.plot([lo, hi], [i, i], color=c, lw=2.2, marker="|", ms=11)
        ax.scatter(v, i, s=60, color=c, zorder=3)
        ax.text(
            max(2, lo) if lo < 85 else 80,
            i - 0.21,
            f"Worst {lo:.1f}%",
            color=c,
            size=10,
            ha="left" if lo < 85 else "center",
        )
    heading(
        fig,
        0.028,
        0.301,
        "C    What happens after four autonomous steps?",
        "Median change in nine-field MSE against Gkeyll at +8 µs · every query edited · lower is better",
    )
    values = {
        r["rule"]: float(r["mse_change"])
        for r in load("feedback") + load("two")
        if r["field"] == "all" and r["us"] == "8"
    }
    for i, (key, name, col) in enumerate(
        [
            ("self", "Remove direct history", GRAY),
            ("lag1", "One coefficient", TEAL),
            ("lag7", "Seven coefficients", TEAL),
            ("two_tokens", "Two-token gate", RUST),
        ]
    ):
        x = 0.028 + 0.25 * i
        fig.text(x, 0.144, f"{100 * values[key]:+.2f}%", size=21, weight="bold", color=col)
        fig.text(x, 0.102, name, color=INK, size=11)
    save(
        fig,
        "stencil",
        "Recovery measures squared distance to intact FAFT relative to removing direct history. A negative value means the substitution is farther from intact.",
    )


def spatial():
    fig = plt.figure(figsize=(14, 8.2))
    title(
        fig,
        "Why does a 90% lag work when mean attention is only 58%?",
        "The previous token matters most where its value differs most from the current token. The weight also changes with position.",
    )
    rows = load("radial")
    groups = {
        key: [r for r in rows if r["panel"] == key and r["radial_patch"].isdigit()]
        for key in ("pilot", "validation")
    }
    p, v = groups.values()
    heading(
        fig,
        0.028,
        0.804,
        "A    Most of the signal is inside the last closed surface",
        "Projected history-message energy by radial patch · separate validation histories",
    )
    heading(
        fig,
        0.562,
        0.804,
        "B    The best coefficient changes across the grid",
        "Fit to the projected lag difference · independent pilot and validation estimates",
    )
    for j, left in enumerate([0.080, 0.604]):
        ax = panel(fig, [left, 0.365, 0.382, 0.34])
        ax.set_xlim(-0.5, 17.5)
        ax.set_xticks([0, 3, 5, 7, 10, 13, 16, 17])
        ax.grid(axis="y", color=LINE)
        ax.set_xlabel("Radial patch  ·  two cells each", fontsize=10, color=GRAY)
        ax.axvspan(-0.5, 5.5, color="#e7f6f2", zorder=-2)
        ax.axvline(5.5, color=GRAY, ls="--", lw=1)
        ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
        if j == 0:
            y = [100 * float(r["message_energy_share"]) for r in v]
            ax.bar(range(18), y, color=[TEAL] * 6 + [RUST] * 12, width=0.8)
            ax.set_ylim(0, 27)
            ax.set_yticks([0, 5, 10, 15, 20, 25])
            ax.text(
                2.5,
                24.7,
                f"Closed: {sum(y[:6]):.1f}%",
                ha="center",
                color=TEAL,
                size=10.5,
                weight="bold",
            )
            ax.text(
                11.5,
                24.7,
                f"Scrape-off layer: {sum(y[6:]):.1f}%",
                ha="center",
                color=RUST,
                size=10.5,
                weight="bold",
            )
        else:
            ax.set_ylim(0, 108)
            ax.set_yticks([0, 25, 50, 75, 100])
            ax.plot(
                range(18),
                [100 * float(r["coefficient"]) for r in p],
                lw=2,
                ls="--",
                color=PURPLE,
                label="Training pilots",
            )
            ax.plot(
                range(18),
                [100 * float(r["coefficient"]) for r in v],
                lw=2,
                marker="o",
                ms=5,
                color=TEAL,
                label="Validation",
            )
            ax.legend(loc="lower left", frameon=False, fontsize=10)
    heading(
        fig,
        0.028,
        0.222,
        "C    The one-coefficient fit, decomposed on the training pilots",
        "The projection of older terms onto the lag-one difference adds a small correction. This is a least-squares identity, not a physical energy balance.",
    )
    m = next(r for r in rows if r["panel"] == "pilot" and r["radial_patch"] == "all")
    for x, label, k in [
        (0.028, "Mean lag-one weight", "mean"),
        (0.284, "Change-weighted mean", "weighted"),
        (0.549, "+   Older terms", "older"),
        (0.783, "=   Fitted coefficient", "coefficient"),
    ]:
        fig.text(x, 0.098, label, color=GRAY, size=10.5)
        fig.text(x, 0.052, f"{float(m[k]):.5f}", color=INK, weight="bold", size=16)
    save(fig, "radial", "")


if __name__ == "__main__":
    rules()
    spatial()
