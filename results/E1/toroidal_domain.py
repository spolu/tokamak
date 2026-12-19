"""Show periodic y at a fixed poloidal angle and the field-aligned TCV grid.

From e1/: uv run --locked --with matplotlib==3.11.2 python ../results/E1/toroidal_domain.py
"""

import numpy as np
from matplotlib.patches import Rectangle
from training_data import (
    AXIS,
    CASE,
    EDGE,
    HERE,
    INK,
    LCFS,
    MUTED,
    SHIFT,
    A,
    canvas,
    heading,
    line,
    miller,
    plt,
    text,
)

H = 965
Q_SEP = 2.6
LY = 0.18426927174562848
R0 = LCFS + 0.02 - AXIS
Q0 = 1.2 + (Q_SEP - 1.2) * (R0 / A) ** 2
WIDTH = np.rad2deg(LY * Q0 / R0)
HALF = WIDTH / 2
REPEAT = "#d8e4ed"


def winding(theta):
    """Toroidal angle of y=0 at the LCFS, from alpha(r,z,0) in the input deck."""
    r, _ = miller(0, theta)
    delta = np.arcsin(CASE.delta)
    angle = theta + delta * np.sin(theta)
    dr_dr = -SHIFT * A / AXIS + np.cos(angle)
    dr_dt = -A * np.sin(angle) * (1 + delta * np.cos(theta))
    dz_dr = CASE.kappa * np.sin(theta)
    dz_dt = CASE.kappa * A * np.cos(theta)
    integrand = (dr_dr * dz_dt - dr_dt * dz_dr) / r
    increments = (integrand[1:] + integrand[:-1]) * np.diff(theta) / 2
    total = np.r_[0, np.cumsum(increments)]
    return 360 * Q_SEP * (total - np.interp(0, theta, total)) / total[-1]


def ring(page):
    ax = page.figure.add_axes([0.053, 1 - 715 / H, 0.31, 496 / H], projection="polar")
    ax.set_ylim(0, 1.08)
    ax.set_axis_off()
    for i, origin in enumerate([0, 120, 240]):
        start = origin - HALF
        angles = np.deg2rad(start + (np.arange(24) + 0.5) * WIDTH / 24)
        ax.bar(
            angles,
            height=0.36,
            width=np.deg2rad(WIDTH / 24),
            bottom=0.62,
            color=EDGE if i == 0 else REPEAT,
            edgecolor="white",
            linewidth=0.95,
        )
        ax.scatter(angles[17], 0.8, s=80, facecolor="#ffab46", edgecolor=INK, lw=1.1, zorder=4)
        ax.plot([np.deg2rad(start)] * 2, [0.57, 1.03], color=INK, lw=1.5)
    for deg in (120, 240):
        ax.text(
            np.deg2rad(deg),
            0.81,
            "COPY",
            ha="center",
            va="center",
            color=MUTED,
            weight="bold",
            bbox={"fc": REPEAT, "ec": "none", "pad": 1.5},
            rotation=deg - 90 if deg < 180 else deg - 270,
            fontsize=12,
        )
    ax.text(
        0,
        0.8,
        "120°",
        ha="center",
        va="center",
        color="white",
        weight="bold",
        fontsize=16,
        bbox={"fc": EDGE, "ec": "none", "pad": 2},
    )
    text(page, 333, 425, "24 cells", 32, INK, True, "center")
    text(page, 333, 463, "5° each", 23, EDGE, True, "center")
    text(page, 333, 503, "at the outer midplane", 17, MUTED, False, "center")
    text(page, 332, 749, "One value, shown at three positions", 20, INK, True, "center")
    text(
        page, 333, 780, "Orange dots are copies, not new measurements.", 17, MUTED, False, "center"
    )


def unrolled(page):
    theta = np.linspace(-np.pi, np.pi, 8193)
    angle = winding(theta)
    np.testing.assert_allclose(angle[[0, 4096, -1]], [-468, 0, 468], atol=1e-8)
    ax = page.figure.add_axes([0.518, 1 - 651 / H, 0.432, 375 / H])
    z = np.rad2deg(theta)
    ax.set_facecolor(REPEAT)
    for k in range(-2, 3):
        center = angle + 360 * k
        ax.fill_betweenx(z, center - HALF, center + HALF, facecolor="#62cdb9", lw=0)
        ax.plot(center, z, lw=1.6, color="#00615a")
        for side in (-1, 1):
            ax.plot(center + side * HALF, z, lw=0.8, color=EDGE)
    for level in np.linspace(-180, 180, 17):
        ax.axhline(level, color="white", lw=0.85 if level else 1.5, alpha=0.86)
    ax.axhline(0, color=INK, lw=1.2, ls=(0, (3, 3)))
    ax.set_xlim(-180, 180)
    ax.set_ylim(-180, 180)
    ax.set_xticks(
        [-180, -120, -60, 0, 60, 120, 180],
        labels=["−180°", "−120°", "−60°", "0°", "60°", "120°", "180°"],
    )
    ax.set_yticks([-180, -90, 0, 90, 180], labels=["−π", "−π/2", "0", "π/2", "π"])
    ax.set_xlabel("Toroidal angle  ·  around the large ring", size=13, color=INK, labelpad=9)
    ax.set_ylabel("Poloidal angle  ·  around the small ring", size=13, color=INK, labelpad=12)
    ax.tick_params(length=0, pad=7, colors=MUTED, labelsize=11)
    for spine in ax.spines.values():
        spine.set_color("#9eb1c1")
    ax.annotate(
        "",
        (-60, 0),
        (60, 0),
        arrowprops={
            "arrowstyle": "<->",
            "color": INK,
            "lw": 1.8,
            "shrinkA": 0,
            "shrinkB": 0,
            "mutation_scale": 13,
        },
    )
    ax.text(
        0,
        0,
        "120°",
        color=INK,
        ha="center",
        va="center",
        fontsize=13,
        weight="bold",
        bbox={"fc": "white", "ec": "none", "pad": 3},
    )
    text(page, 739, 232, "At the last closed flux surface  ·  κ = 1.7, δ = +0.60", 19, MUTED)
    text(
        page,
        740,
        749,
        "16 steps go once around the small ring, following the field.",
        20,
        INK,
        True,
    )
    text(
        page,
        740,
        780,
        "The dark line winds 2.6 times around the large ring. Left and right edges meet.",
        17,
        MUTED,
    )


def draw():
    np.testing.assert_allclose(WIDTH, 120, atol=1e-8)
    fig, page = canvas(H)
    text(page, 55, 39, "GKEYLL    /    TCV MILLER SCAN    /    PERIODIC BOUNDARIES", 16, EDGE, True)
    text(page, 53, 92, "24 binormal cells cover one third of the torus", 44, INK, True)
    text(
        page,
        55,
        139,
        "At each radius and poloidal angle, Gkeyll evolves one 120° interval. Periodic boundaries repeat it twice to fill 360°.",
        21,
        MUTED,
    )
    line(page, [(55, 168), (1545, 168)])
    line(page, [(670, 198), (670, 787)])
    heading(page, 55, 206, "01", "One ring, viewed from above")
    heading(page, 739, 206, "02", "The magnetic surface, unrolled")
    ring(page)
    unrolled(page)
    page.add_patch(Rectangle((0, 821), 1600, 144, fc=INK))
    text(page, 55, 855, "Green: simulated", 20, "#7de7cf", True)
    text(page, 320, 855, "Gray: repeated", 20, "#cbdce8", True)
    text(page, 566, 855, "At fixed radius and poloidal angle:  f(φ + 120°) = f(φ).", 20, "white")
    text(
        page,
        55,
        897,
        "This assumption rules out patterns that differ between the three sectors. It allows toroidal modes n = 0, 3, 6, … but not n = 1 or 2.",
        19,
        "white",
    )
    text(
        page,
        55,
        937,
        "Gkeyll TCV Miller input deck  ·  Radius held fixed for illustration; the model uses 36 radial cells. The diagram shows coordinates, not turbulence values.",
        15.5,
        "#cbdce8",
    )
    fig.savefig(HERE / "toroidal-domain.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    draw()
