"""Draw measured H100 solver gains from public aggregates, never projections."""

import argparse
import csv
import math
from pathlib import Path
from statistics import median

from crossover import endpoint_flag, endpoints, read_pairs
from score import group, read_trials

ROOT = Path(__file__).parent
GOAL = 330
INK, MUTED, RULE = "#112941", "#495F74", "#DEE6EC"
CONTROL, CANDIDATE, TARGET = "#506987", "#007B70", "#AC530D"


def timing(row):
    return row["loop_s"] / row["us"]


def experiments():
    pilot = group(read_trials(ROOT / "h100/trials.csv"), True)
    stock, grid = [[timing(row) for row in pilot[k]] for k in ("stock", "grid")]
    # The unpaired pilot preceded the formal 29-quantity crossover gate.
    yield "Flux grids", "Stock", "Smaller grids", stock, grid, None
    for combined, name, control, candidate in [
        (False, "Diffusion", "Stock", "Direct kernel"),
        (True, "Combined", "Direct kernel", "Direct + grids"),
    ]:
        folder = ROOT / ("h100-03" if combined else "h100-02")
        _, pairs = read_pairs(folder, combined)
        with (folder / "pairs.csv").open() as stream:
            errors = endpoints(csv.DictReader(stream))
        yield (
            name,
            control,
            candidate,
            [timing(a) for a, _ in pairs],
            [timing(b) for _, b in pairs],
            not any(map(endpoint_flag, errors.values())),
        )


def draw(tests, output):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator

    n = len(tests)
    height = 2.45 + 1.65 * n
    fig = plt.figure(figsize=(11.6, height), facecolor="white")
    left, right = 0.235, 0.755
    ax = fig.add_axes([left, 0.89 / height, right - left, (height - 2.22) / height])
    all_values = [v for _, _, _, a, b, _ in tests for v in a + b] + [GOAL]
    low = math.floor((min(all_values) - 4) / 10) * 10
    high = math.ceil((max(all_values) + 4) / 10) * 10
    ax.set(xlim=(low, high), ylim=(-0.5, n - 0.35), yticks=[])
    ax.xaxis.set_major_locator(FixedLocator(range(low, high + 1, 10)))
    ax.tick_params(axis="x", colors=MUTED, labelsize=10, length=0, pad=8)
    ax.spines[:].set_visible(False)
    ax.grid(axis="x", color=RULE, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.axvline(GOAL, color=TARGET, lw=1.4, linestyle=(0, (4, 3)), zorder=1)
    ax.text(
        GOAL,
        1.035,
        f"Target {GOAL}",
        transform=ax.get_xaxis_transform(),
        color=TARGET,
        weight="bold",
        ha="center",
        fontsize=10,
    )
    fig.text(
        0.026,
        1 - 0.39 / height,
        "Gkeyll on H100  /  Solver gains",
        color=INK,
        fontsize=21,
        weight="bold",
    )
    fig.text(
        0.026,
        1 - 0.72 / height,
        "TCV Miller   ·   00225, frames 505 → 506   ·   Loop seconds per simulated µs   ·   Lower is better",
        color=MUTED,
        fontsize=11.5,
    )

    def label(x, y, s, **kwargs):
        fig.text(
            x, (0.89 + (y + 0.5) / (n + 0.15) * (height - 2.22)) / height, s, va="center", **kwargs
        )

    for i, (name, control, candidate, a, b, passed) in enumerate(tests):
        y = n - 1 - i
        paired = passed is not None
        ratio = median(x / z for x, z in zip(a, b, strict=True)) if paired else median(a) / median(b)
        design = f"{len(a)} same-GPU pairs" if paired else f"{len(a)} per arm · unpaired"
        label(0.026, y + 0.355, f"{i + 1:02d}   {name}", fontsize=13.5, color=INK, weight="bold")
        label(0.974, y + 0.09, f"{ratio:.3f}×", fontsize=19, ha="right", color=INK, weight="bold")
        label(0.974, y - 0.095, design, fontsize=9.5, ha="right", color=MUTED)
        # Outcome of each study's published endpoint checks, separate from speed.
        status = {
            None: "Wider endpoint spread",
            True: "Endpoint screen passed",
            False: "Endpoint screen failed",
        }[passed]
        label(0.974, y - 0.255, status, fontsize=9.5, ha="right", color=CANDIDATE if passed else TARGET)
        for dy, arm, values, color in [(0.08, control, a, CONTROL), (-0.225, candidate, b, CANDIDATE)]:
            center = median(values)
            label(0.026, y + dy, arm, fontsize=11, color=color)
            label(0.212, y + dy, f"{center:.2f}", fontsize=11.5, weight="bold", color=color, ha="right")
            ax.plot([min(values), max(values)], [y + dy] * 2, color=color, lw=2, solid_capstyle="round")
            # Stack nearby observations vertically without changing their x values.
            points = []
            dx = 72 * 11.6 * (right - left) / (high - low)
            for x in sorted(values, key=lambda x: abs(x - center)):
                for offset in (0, 11, -11, 19, -19, 27, -27, 35, -35):
                    if offset == 0 and abs(x - center) * dx < 11:
                        continue
                    if all(
                        math.hypot((x - other) * dx, offset - level) >= 8 for other, level in points
                    ):
                        points.append((x, offset))
                        break
                else:
                    raise ValueError(f"Cannot fit all observations for {name}: {arm}")
            scale = (n + 0.15) / (72 * (height - 2.22))
            ax.scatter(
                [x for x, _ in points],
                [y + dy + level * math.copysign(scale, dy) for _, level in points],
                s=31,
                edgecolors=color,
                facecolors="white",
                lw=1.5,
                zorder=3,
            )
            ax.scatter(
                center, y + dy, marker="D", s=96, color=color, edgecolors="white", lw=1.1, zorder=4
            )
        if i:
            ax.axhline(y + 0.49, color=RULE, lw=1, clip_on=False, xmin=-0.40, xmax=1.41)
    fig.text(0.026, 0.22 / height, "○  Run     ◆  Median     ━  Min–max", fontsize=10, color=MUTED)
    fig.text(
        0.974,
        0.22 / height,
        "Speedup: ratio of medians for 01; median same-GPU ratio for paired tests.",
        ha="right",
        fontsize=9.5,
        color=MUTED,
    )
    fig.savefig(output, dpi=180, metadata={"Software": "gkeyll-gpu/gains.py"})
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "gains.png")
    draw(list(experiments()), parser.parse_args().output)
