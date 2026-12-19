"""Draw the E1 data layout from the model contract and the TCV Miller input deck.

From e1/: uv run --locked --with matplotlib==3.11.2 python ../results/E1/training_data.py
No exported field values are used here. See training_example.py for a private real window.
"""

import sys
from pathlib import Path

import matplotlib as mpl
import numpy as np

mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.patches import FancyBboxPatch, Polygon, Rectangle

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "e1"))
from forecast.data import CONTROLS, FIELDS, GRID, STATIC
from forecast.exports import cohort

INK, MUTED, LINE = "#102d44", "#446078", "#c6d6df"
EDGE, SOL, BLUE = "#008779", "#dd692d", "#2056ad"
PAPER = "#f9fbfc"
CASE = next(c for c in cohort("train32") if c.sid == "00222")
# input.c: r_x, R_rtheta and Z_rtheta. Plot height relative to the magnetic axis.
AXIS, SHIFT, LCFS = 0.8727315068, 0.2, 1.0968432365089495
A = (AXIS - np.sqrt(AXIS * (AXIS - 2 * SHIFT * (LCFS - AXIS)))) / SHIFT


def miller(x, theta):
    r = A + x  # x here is the radial coordinate RELATIVE to the LCFS, in m.
    angle = theta + np.arcsin(CASE.delta) * np.sin(theta)
    return AXIS - SHIFT * r**2 / (2 * AXIS) + r * np.cos(angle), CASE.kappa * r * np.sin(theta)


def canvas(h):
    fig = plt.figure(figsize=(16, h / 100), facecolor=PAPER)
    ax = fig.add_axes((0, 0, 1, 1), xlim=(0, 1600), ylim=(h, 0))
    ax.set_axis_off()
    return fig, ax


def text(ax, x, y, s, size=19, color=INK, bold=False, align="left", **kwargs):
    ax.text(
        x,
        y,
        s,
        ha=align,
        va="center",
        color=color,
        size=size * 0.72,
        weight="bold" if bold else "normal",
        **kwargs,
    )


def line(ax, points, c=LINE, w=1, **kwargs):
    ax.plot(*np.asarray(points).T, color=c, lw=w, solid_capstyle="round", **kwargs)


def heading(ax, x, y, n, s):
    text(ax, x, y, n, 20, EDGE, True)
    text(ax, x + 47, y, s, 26, INK, True)


def torus(ax):
    """Orthographic cutaway of the envelope, not a reconstruction of wall hardware."""
    tilt, cut = np.deg2rad([34, 54])
    p, t = np.meshgrid(np.linspace(cut, 2 * np.pi - cut, 221), np.linspace(0, 2 * np.pi, 121))

    def project(x, theta, phi):
        r, z = miller(x, theta)
        back = -r * np.cos(phi)
        u = r * np.sin(phi)
        v = back * np.sin(tilt) + z * np.cos(tilt)
        depth = z * np.sin(tilt) - back * np.cos(tilt)
        return np.stack((u, v, depth), axis=-1)

    def page(v):
        return v[..., :2] * [148, -148] + [232, 400]

    # Front-facing quads with a diffuse light and faint meridians.
    pts = project(0.08, t, p)
    faces = np.stack((pts[:-1, :-1], pts[:-1, 1:], pts[1:, 1:], pts[1:, :-1]), axis=2)
    n = np.cross(faces[:, :, 1] - faces[:, :, 0], faces[:, :, 3] - faces[:, :, 0])
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    visible = n[..., 2] > 0
    shade = np.clip(n @ [-0.38, 0.78, 0.49], 0, 1) ** 0.72
    base = np.array([43, 76, 100]) + shade[..., None] * [164, 151, 139]
    i, j = np.indices(visible.shape)
    base[(j % 11 == 0) | (i % 10 == 0)] *= 0.91
    order = np.argsort(faces[visible][..., 2].mean(1))
    colors = base[visible][order] / 255
    ax.add_collection(
        PolyCollection(
            page(faces[visible][order]), facecolors=colors, edgecolors=colors, linewidths=0.32
        )
    )
    for angle in (cut, -cut):
        for x, color in [(0.08, "#ffb174"), (0, "#31b8a6"), (-0.04, "#e6eef4")]:
            v = page(project(x, np.linspace(0, 2 * np.pi, 257), angle))
            ax.add_patch(Polygon(v, fc=color, ec=INK if x == 0 else "#43617a", lw=1.2, zorder=2))
    text(ax, 232, 534, "Tokamak cutaway", 19, INK, True, "center")
    text(ax, 232, 562, "Opening for illustration only", 16, MUTED, False, "center")


def section(ax):
    def path(x, theta):
        r, z = miller(x, theta)
        return np.column_stack((580 + 298 * (r - AXIS), 395 - 298 * z))

    theta = np.linspace(-np.pi, np.pi, 513)
    for x, color in [(0.08, "#ffc28e"), (0, "#60cfbd"), (-0.04, "#e6eef4")]:
        ax.add_patch(Polygon(path(x, theta), fc=color, ec="none"))
    for i, x in enumerate(np.linspace(-0.04, 0.08, 37)):
        line(ax, path(x, theta), EDGE if i < 12 else SOL, 0.4, alpha=0.47)
    for angle in np.linspace(-np.pi, np.pi, 16, endpoint=False):
        line(ax, path(np.linspace(-0.04, 0.08, 61), angle), INK, 0.65, alpha=0.5)
    line(ax, path(0, theta), INK, 1.7)
    line(ax, path(-0.04, theta), EDGE, 1.2)
    line(ax, path(0.08, theta), SOL, 1.2)
    text(ax, 576, 380, "Core", 19, INK, True, "center")
    text(ax, 576, 405, "excluded", 15, MUTED, False, "center")
    line(ax, [(476, 395), path(0, np.pi)[0]], INK, 3.2)
    line(ax, [(441, 373), (441, 395), (476, 395)], INK, 1)
    text(ax, 441, 357, "Limiter", 16, MUTED, False, "center")
    line(ax, [[650, 395], [694, 395]], INK, 1)
    text(ax, 700, 383, "Outer", 16, MUTED)
    text(ax, 700, 405, "midplane", 16, MUTED)
    text(ax, 579, 576, "Poloidal section", 19, INK, True, "center")
    # Same radial colors and cell count as on the unrolled mesh.
    for i in range(36):
        ax.add_patch(Rectangle((56 + i * 19.5, 616), 18.3, 17, fc=EDGE if i < 12 else SOL))
    text(ax, 56, 601, "Confined edge  ·  12 cells", 16, EDGE, True)
    text(ax, 308, 601, "Scrape-off layer  ·  24 cells on open field lines", 16, "#ad4613", True)
    line(ax, [(289.5, 612), (289.5, 640)], INK, 1.5)
    text(ax, 56, 655, "−4 cm", 17, MUTED)
    text(ax, 290, 655, "0  ·  Last closed flux surface", 17, INK, True, "center")
    text(ax, 758, 655, "+8 cm", 17, MUTED, False, "right")


def mesh(ax):
    # Three faces of the logical mesh. Draw one line at every cell edge.
    corner = np.array([848, 337])
    x, y, z = np.array([288, 0]), np.array([120, -84]), np.array([0, 168])

    def face(o, u, v, nu, nv, colors):
        for a, b, color in colors:
            start, end = o + a * u, o + b * u
            ax.add_patch(Polygon([start, end, end + v, start + v], fc=color, ec="none"))
        for p, q, count in [(u, v, nu), (v, u, nv)]:
            for i in range(count + 1):
                start = o + i * p / count
                line(
                    ax,
                    [start, start + q],
                    INK,
                    0.9 if i in (0, count) else 0.38,
                    alpha=0.8 if i in (0, count) else 0.4,
                )

    nx, ny, nz = GRID
    face(corner, x, y, nx, ny, [(0, 1 / 3, "#a4e7db"), (1 / 3, 1, "#ffdab8")])
    face(corner, x, z, nx, nz, [(0, 1 / 3, "#56ceba"), (1 / 3, 1, "#ffb479")])
    face(corner + x, y, z, ny, nz, [(0, 1, "#ee9259")])
    sep = corner + x / 3
    line(ax, [sep + y, sep, sep + z], INK, 2)
    text(ax, 993, 528, "36  radial", 19, INK, True, "center")
    text(ax, 1172, 493, "24", 19, INK, True, rotation=35)
    text(ax, 827, 420, "16", 18, INK, True, "center", rotation=90)
    for i, (title, first, second) in enumerate(
        [
            ("x   Radial", "36 cells across 12 cm", "3.33 mm per cell"),
            ("y   Binormal", "24 cells · 18.43 cm in y", "Periodic · 120° toroidally"),
            ("z   Along the field", "16 cells per poloidal turn", "−π to π in steps of 22.5°"),
        ]
    ):
        top = 260 + 104 * i
        text(ax, 1293, top, title, 19, INK, True)
        text(ax, 1293, top + 28, first, 17, MUTED)
        text(ax, 1293, top + 51, second, 17, MUTED)
    text(ax, 822, 592, "13,824 cells  ×  9 fields  =  124,416 values", 29, INK, True)
    text(
        ax,
        823,
        627,
        "One frame contains all 36 × 24 × 16 spatial cell averages per field.",
        19,
        MUTED,
    )
    text(
        ax,
        823,
        656,
        "The model groups 2 × 2 × 2 cells into a patch: 1,728 patches per frame.",
        18,
        MUTED,
    )


def channels(ax):
    for x, s in [(56, "QUANTITY"), (432, "ELECTRONS"), (605, "DEUTERIUM IONS")]:
        text(ax, x, 788, s, 15, MUTED, True)
    rows = [
        ("Number density", r"M_0"),
        ("Parallel particle flux", r"M_1"),
        ("Parallel second moment", r"M_{2\parallel}"),
        ("Perpendicular second moment", r"M_{2\perp}"),
    ]
    for j, (label, symbol) in enumerate(rows):
        y = 832 + j * 46
        line(ax, [(56, y - 23), (755, y - 23)])
        text(ax, 56, y, label, 19)
        for x, species, color in [(481, "e", BLUE), (673, "i", EDGE)]:
            text(ax, x, y, f"${symbol}^{{({species})}}$", 24, color, True, "center")
    line(ax, [(56, 993), (755, 993)])
    text(ax, 56, 1018, "Electrostatic potential", 19)
    text(ax, 432, 1018, "φ    One shared field", 19, INK, True)
    text(ax, 56, 1063, "The inputs are moments, not the full velocity distributions.", 17, MUTED)


def forecast(ax):
    text(
        ax,
        823,
        787,
        "Four-frame example   /   One step ≈ 2 µs   /   Times relative to t",
        18,
        MUTED,
    )
    for j in range(2):
        y = 831 + 88 * j
        for i in range(5):
            dt = (i + j - 3) * 2
            x = 823 + i * 118 + (91 if i == 4 else 0)
            pred = dt > 0
            ax.add_patch(
                FancyBboxPatch(
                    (x, y),
                    103,
                    56,
                    boxstyle="round,pad=0,rounding_size=6",
                    fc=BLUE if pred else "#e1eaf1",
                    ec="none",
                )
            )
            label = "t" if dt == 0 else f"t {('+' if pred else '−')} {abs(dt)}"
            text(ax, x + 51.5, y + 28, label, 20, "white" if pred else INK, True, "center")
        ax.annotate(
            "",
            (1371, y + 28),
            (1291, y + 28),
            arrowprops={"arrowstyle": "-|>", "color": BLUE, "lw": 2, "mutation_scale": 15},
        )
    line(ax, [(1436, 891), (1436, 903), (1230, 903)], BLUE, 1.5)
    ax.annotate(
        "",
        (1230, 918),
        (1230, 902),
        arrowprops={"arrowstyle": "-|>", "color": BLUE, "lw": 1.5, "mutation_scale": 12},
    )
    text(ax, 823, 1009, "Gray = simulation frame. Blue = model prediction.", 18, BLUE, True)
    text(
        ax,
        823,
        1037,
        "Train on the first step. For a rollout, drop the oldest frame and",
        18,
        MUTED,
    )
    text(
        ax,
        823,
        1063,
        "feed back the prediction. No future measurements enter the model.",
        18,
        MUTED,
    )


def draw():
    assert GRID == (36, 24, 16) and len(FIELDS) == 9 and FIELDS[-1] == "phi"
    assert len(cohort("train32")) == 32 and sum(STATIC.values()) == 11 and len(CONTROLS) == 3
    assert np.isclose(miller(0, 0)[0], LCFS)
    fig, ax = canvas(1200)
    text(ax, 55, 41, "GKEYLL    /    TCV MILLER SCAN    /    E1    /    AXIAL-T", 16, EDGE, True)
    text(ax, 1545, 41, "32 TRAINING RUNS     •     27,126 SAVED FRAMES", 16, MUTED, True, "right")
    text(ax, 53, 95, "What the model sees at the tokamak edge", 46, INK, True)
    text(
        ax,
        55,
        143,
        "Each prediction advances nine 3D fields by about 2 µs, on both sides of the last closed magnetic surface.",
        22,
        MUTED,
    )
    for y in (172, 691):
        line(ax, [(55, y), (1545, y)])
    for a, b in [(202, 660), (720, 1070)]:
        line(ax, [(788, a), (788, b)])
    heading(ax, 55, 211, "01", "A thin band around the plasma")
    heading(ax, 823, 211, "02", "The same band in grid coordinates")
    torus(ax)
    section(ax)
    mesh(ax)
    heading(ax, 55, 735, "03", "Nine quantities in every cell")
    heading(ax, 823, 735, "04", "How a forecast becomes an input")
    channels(ax)
    forecast(ax)
    ax.add_patch(Rectangle((0, 1101), 1600, 99, fc=INK))
    text(ax, 55, 1131, "Fixed for each run", 19, "#78e0d1", True)
    text(
        ax,
        274,
        1131,
        "11 geometry channels per cell  +  3 controls: elongation κ, triangularity δ and heating power.",
        19,
        "white",
    )
    text(
        ax,
        55,
        1170,
        "Example: κ = 1.7, δ = +0.60, 1 MW.   Schematic based on the Gkeyll input deck and E1 loader.   A. C. D. Hoffmann et al.  ·  doi:10.1088/1741-4326/ae4eff",
        15.5,
        "#c2d6e3",
    )
    fig.savefig(HERE / "training-data.png", dpi=175)
    plt.close(fig)


if __name__ == "__main__":
    draw()
