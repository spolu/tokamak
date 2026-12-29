"""E5 shaping atlas. Public static summaries and a self-contained private explorer."""

import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np
from forecast import e5_panel

from .profiles import DELTAS, KAPPAS, METRICS, POWERS, RADII, SITES, guard, require

SLICES = {5: "Edge", 12: "Separatrix", 26: "Scrape-off layer"}
COLORS = ["#112954", "#20578d", "#198a9d", "#4eb39c", "#a3d986", "#ffe17b"]
SIGNED = ["#166797", "#60adcf", "#f4f3ea", "#ed9d62", "#ac3b30"]
INK = "#122842"
MUTED = "#50677c"
SYMBOLS = ["nₑ", "Tₑ", "Tᵢ", "Γ", "Qₑ", "Qᵢ"]


def load(path):
    guard(path)
    roster = {c.sid: c for c in e5_panel.training()}
    data = {sid: {"A": {}, "B": {}} for sid in roster}
    with path.open() as f:
        for r in csv.DictReader(f):
            c = roster[r["run"]]
            win = r["window"]
            x = int(r["cell"])
            w = data[c.sid][win]
            require(
                x not in w and x in RADII and abs(float(r["x_cm"]) - ((x + 0.5) / 3 - 4)) < 1e-6,
                "Cell identity",
            )
            require(
                (c.kappa, c.delta, c.power)
                == tuple(float(r[k]) for k in ("kappa", "delta", "power_MW")),
                "Parameter mismatch",
            )
            gap = int(r["ne_bad"]) + int(r["ni_bad"])
            start, end = float(r["first_us"]), float(r["last_us"])
            require(
                0 <= gap <= 4800 and start > 0 and abs(end - start - 198) < 0.11, "Window or support"
            )
            stats = []
            for k in METRICS:
                group = [r[k + suffix] for suffix in ("", "_se", "_short", "_drift")]
                require(all(bool(val) == (gap == 0) for val in group), "Unexpected missing estimate")
                if gap:
                    stats.append(None)
                    continue
                v, se, short, drift = map(float, group)
                require(
                    np.isfinite(v)
                    and np.isfinite(se)
                    and se >= 0
                    and short in (0, 1)
                    and drift in (0, 1),
                    "Bad measurement",
                )
                stats.append([v, se, int(short), int(drift)])
            w[x] = [start, end, stats]
    result = []
    for sid, c in roster.items():
        a, b = data[sid].values()
        require(tuple(a) in (SITES, RADII) and tuple(a) == tuple(b), "Wrong radial coverage")
        for w in (a, b):
            require(len({tuple(z[:2]) for z in w.values()}) == 1, "Mixed times")
        require(abs(b[12][0] - a[12][1] - 2) < 0.11, "Mixed windows")
        result.append(dict(run=sid, k=c.kappa, d=c.delta, p=c.power, **data[sid]))
    return result


def grid(cases, cell, metric):
    values = np.full((4, 8, 8), np.nan)
    for case in cases:
        sample = case["B"][cell][2][metric]
        require(sample is not None, "Missing measurement on atlas slice")
        loc = POWERS.index(case["p"]), KAPPAS.index(case["k"]), DELTAS.index(case["d"])
        require(np.isnan(values[loc]), "Duplicate case")
        values[loc] = sample[0]
    require(list(np.isfinite(values).sum((1, 2))) == [56, 55, 55, 54], "Incomplete map")
    return values


def draw(cases, cell, dest):
    import matplotlib as mpl

    mpl.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, Normalize, TwoSlopeNorm
    from matplotlib.patches import Rectangle

    fig = plt.figure(figsize=(14, 15.2), facecolor="white")

    def label(x, y, s, size=11, weight="normal", color=INK, **kw):
        fig.text(x, y, s, ha="left", va="center", color=color, fontsize=size, weight=weight, **kw)

    x_cm = (cell + 0.5) / 3 - 4
    label(0.025, 0.969, "Shaping atlas", 25, "bold")
    label(
        0.304,
        0.968,
        f"{SLICES[cell]}   /   {x_cm:+.2f} cm from the separatrix",
        17,
        "normal",
        "#126779",
    )
    label(
        0.025,
        0.936,
        "Gkeyll   /   220 training runs     ·     Final 200 µs at the outboard midplane     ·     One color scale per row across all four powers",
        12,
        color=MUTED,
    )
    left = 0.21
    pitch = 0.175
    width = 0.161
    height = 0.119
    step = 0.133
    for j, p in enumerate(POWERS):
        x = left + j * pitch
        fig.text(
            x + width / 2,
            0.894,
            f"{p:g} MW",
            ha="center",
            va="center",
            fontsize=15,
            weight="bold",
            color=INK,
        )
    label(0.025, 0.894, "HEATING POWER   →", 10, "bold", MUTED)
    for i, (_, (name, unit, _)) in enumerate(METRICS.items()):
        y = 0.869 - i * step - height
        v = grid(cases, cell, i)
        lo, hi = np.nanmin(v), np.nanmax(v)
        diverge = lo < 0 < hi
        norm = TwoSlopeNorm(0, lo, hi) if diverge else Normalize(lo, hi)
        cmap = LinearSegmentedColormap.from_list("scale", SIGNED if diverge else COLORS)
        label(0.025, y + 0.082, SYMBOLS[i], 19, "bold")
        label(0.025, y + 0.056, name, 11, "bold")
        label(0.025, y + 0.034, unit, 10, color=MUTED)
        for j, block in enumerate(v):
            ax = fig.add_axes((left + j * pitch, y, width, height))
            ax.set_facecolor("#e2e8ef")
            im = ax.imshow(
                block, cmap=cmap, norm=norm, origin="lower", aspect="auto", interpolation="nearest"
            )
            ax.set(xticks=range(8), yticks=range(8))
            ax.set_yticklabels([f"{k:.1f}" for k in KAPPAS] if j == 0 else [])
            if i == len(METRICS) - 1:
                ax.set_xticklabels(
                    [f"{d:+.2f}".replace("0.", ".") for d in DELTAS],
                    rotation=45,
                    ha="right",
                    rotation_mode="anchor",
                )
            else:
                ax.set_xticklabels([])
            if not j:
                ax.set_ylabel("κ", rotation=0, labelpad=9, fontsize=12, weight="bold", color=MUTED)
            ax.tick_params(length=0, pad=4, labelsize=9.5, colors=MUTED)
            for s in ax.spines.values():
                s.set_visible(False)
            for a, b in zip(*np.where(np.isnan(block)), strict=True):
                if np.all(np.isnan(v[:, a, b])):
                    ax.plot([b - 0.32, b + 0.32], [a - 0.33, a + 0.33], lw=1, color="#8497a7")
                else:
                    ax.text(b, a, "×", size=14, color=INK, ha="center", va="center")
            for edge in np.arange(0.5, 7):
                ax.axhline(edge, color="white", lw=0.6, alpha=0.72)
                ax.axvline(
                    edge,
                    color="white",
                    lw=1.65 if edge == 3.5 else 0.6,
                    alpha=1 if edge == 3.5 else 0.72,
                )
        cb = fig.colorbar(
            im,
            cax=fig.add_axes((0.915, y + 0.004, 0.011, height - 0.008)),
            ticks=[lo, 0 if diverge else (lo + hi) / 2, hi],
        )
        cb.ax.set_yticklabels([f"{t:.1f}".replace("-", "−") for t in cb.get_ticks()])
        cb.ax.tick_params(length=0, pad=6, colors=MUTED, labelsize=10)
        cb.outline.set_visible(False)
    label(0.025, 0.051, "κ   Elongation   ↑", 11, "bold")
    label(0.21, 0.051, "δ   Signed triangularity   →", 11, "bold")
    fig.add_artist(
        Rectangle((0.50, 0.044), 0.015, 0.014, facecolor="#e2e8ef", transform=fig.transFigure)
    )
    label(0.505, 0.051, "/", 11, color=MUTED)
    label(0.521, 0.051, "Held out", 11, color=MUTED)
    label(0.64, 0.051, "×   Archive unavailable", 11, color=MUTED)
    label(
        0.025,
        0.021,
        "Γ = turbulent electron E×B flux.  Q = signed conductive heat flux.  Positive is outward.  No interpolation.  Source: Hoffmann et al. · TCV Miller scan.",
        10,
        color=MUTED,
    )
    fig.savefig(dest, dpi=150)
    plt.close(fig)


def build_html(cases, *, pilot=False, dense=None):
    packed = {
        "cases": cases,
        "metrics": [[name, unit] for name, unit, _ in METRICS.values()],
        "symbols": SYMBOLS,
        "colors": COLORS,
        "signed": SIGNED,
        "kappas": KAPPAS,
        "deltas": DELTAS,
        "powers": POWERS,
        "pilot": pilot,
    }
    if dense is not None:
        require(pilot and len(dense["cases"]) == 1020, "Dense grid needs the pilot")
        packed["dense"] = dense
    template = Path(__file__).with_name("explorer.html").read_text()
    content = json.dumps(packed, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    require(template.count("/*DATA*/") == 1 and "<" not in content, "Bad payload")
    return template.replace("/*DATA*/", content)


def render(source, dest, viewer=False):
    guard(source, dest)
    cases = load(source)
    dest.mkdir(parents=True, exist_ok=True)
    if viewer:
        (dest / "index.html").write_text(build_html(cases))
    for cell, name in zip(SITES, ("edge", "separatrix", "sol"), strict=True):
        draw(cases, cell, dest / (name + ".png"))


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--viewer", action="store_true")
    render(**vars(p.parse_args()))
