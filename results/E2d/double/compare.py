"""Run from the repo root: uv run --no-project --with matplotlib==3.11.2 python -m results.E2d.double.compare"""

from pathlib import Path

from results.E2d.big.curves import INK, METRICS, MODELS, MUTED, Line2D, NullLocator, load, plot, plt

HERE = Path(__file__).resolve().parent
SCHEDULES = [("2× · 400k targets", "#007859"), ("5× · 1M targets", "#7352a1")]


def compare(short, long, dest):
    """Compare only like sizes at common measured checkpoints. Never extend the shorter curve."""
    if set(short) != set(long) or set(short) != set(MODELS):
        raise ValueError("Missing model size")
    fig, axes = plt.subplots(3, 3, figsize=(15.4, 11.3), sharey="col")
    fig.subplots_adjust(left=0.095, right=0.975, bottom=0.11, top=0.825, hspace=0.46, wspace=0.21)
    fig.text(
        0.028,
        0.942,
        "FAFT zero-shift   /   Training schedule",
        color=INK,
        fontsize=22,
        weight="bold",
    )
    fig.legend(
        handles=[Line2D([], [], lw=3, color=c, label=s) for s, c in SCHEDULES],
        loc="center right",
        bbox_to_anchor=(0.98, 0.951),
        ncol=2,
        frameon=False,
        labelcolor=INK,
        fontsize=13,
    )
    fig.text(
        0.03,
        0.902,
        "Same size, seed and targets in each row. Learning-rate warmup and decay scale with the planned run length.",
        color=MUTED,
        fontsize=13,
    )
    for i, job in enumerate(MODELS):
        groups = (short[job], long[job])
        shared = sorted((set(groups[0]["monitor"]) & set(groups[1]["monitor"])) - {0})
        if not shared or shared != list(range(10000, max(shared) + 1, 10000)):
            raise ValueError("Missing common checkpoints")
        fig.text(0.026, 0.747 - i * 0.271, job.upper(), color=INK, fontsize=17, weight="bold")
        fig.text(0.026, 0.721 - i * 0.271, f"{MODELS[job][0] / 1e6:.2f}M", color=MUTED, fontsize=11)
        for ax, (metric, head) in zip(axes[i], METRICS, strict=True):
            if not i:
                ax.set_title(head, loc="left", fontsize=14, color=INK, pad=10)
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_axisbelow(True)
            ax.spines[:].set_visible(False)
            ax.grid(color="#dfe6ec", lw=0.8)
            ax.tick_params(length=0, pad=5, colors=MUTED, labelsize=10, labelleft=True)
            ax.xaxis.set_minor_locator(NullLocator())
            ax.yaxis.set_minor_locator(NullLocator())
            key = "valid_" + metric
            for g, (_, c) in zip(groups, SCHEDULES, strict=True):
                x = [n / 1000 for n in shared]
                y = [g["monitor"][n][key] for n in shared]
                ax.plot(x, y, lw=2.1, color=c, marker="." if len(x) == 1 else None)
                for n in set(groups[0]["full"]) & set(groups[1]["full"]):
                    ax.plot(
                        n / 1000,
                        g["full"][n][key],
                        "o",
                        mec=c,
                        mfc="white",
                        ms=7,
                        mew=1.8,
                        zorder=4,
                    )
            last = shared[-1] / 1000
            ticks = [v for v in (10, 20, 30, 40, 60, 80, 100, 150, 200, 300, 400) if v <= last]
            if last > 160:
                ticks = [v for v in ticks if v not in (30, 60, 80, 150, 300)]
            if last != ticks[-1] and last > 1.16 * ticks[-1]:
                ticks.append(int(last))
            ax.set_xlim(9, last * 1.1)
            ax.set_xticks(ticks, labels=[f"{t}k" for t in ticks])
            ax.set_xlabel("Sampled targets", color=MUTED, labelpad=6, size=11)
    for ax in axes[0]:
        lo, hi = ax.get_ylim()
        ys = [
            a * 10.0**b
            for b in (-4, -3, -2, -1, 0)
            for a in (1, 1.2, 1.5, 2, 2.5, 3, 4, 5, 6, 7, 8, 9)
            if lo <= a * 10.0**b <= hi
        ]
        if len(ys) > 10:
            ys = ys[::2]
        ax.set_yticks(ys, labels=[f"{v:g}" for v in ys])
    fig.text(
        0.028,
        0.047,
        "Validation MSE (lower is better). Lines: fixed windows. Hollow markers: full validation. Each row ends at its last shared checkpoint. Both axes logarithmic.",
        color=MUTED,
        fontsize=11,
    )
    fig.savefig(dest, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    short = load(HERE / "losses.csv", budget=400_000)
    long = load(HERE.parent / "big/losses.csv")
    plot(short, HERE / "curves.png", title="400k-target schedule")
    compare(short, long, HERE / "comparison.png")
