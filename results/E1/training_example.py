"""Private inspection only. Render one actual train32 window; never publish the field image.

From e1/: uv run --locked --with matplotlib==3.11.2 python ../results/E1/training_example.py
Requires a verified local E1 pilot export. No downloads or validation/test access.
"""

import json
import os

import numpy as np
from matplotlib import colors
from matplotlib.patches import Rectangle
from training_data import BLUE, CASE, EDGE, FIELDS, GRID, HERE, INK, MUTED, canvas, line, plt, text

from forecast.data import assemble, clock, origins
from forecast.exports import verify

ROOT = HERE.parents[1] / "e1/.private"
HEIGHT = 1620
# Eight moments and the potential, arranged by physical quantity rather than file order.
PANELS = (
    ("elc_M0", "Electron density", "m⁻³"),
    ("ion_M0", "Ion density", "m⁻³"),
    ("phi", "Electrostatic potential", "V"),
    ("elc_M1", "Electron parallel flux", "m⁻² s⁻¹"),
    ("elc_M2par", "Electron parallel M₂", "m⁻¹ s⁻²"),
    ("elc_M2perp", "Electron perpendicular M₂", "m⁻¹ s⁻²"),
    ("ion_M1", "Ion parallel flux", "m⁻² s⁻¹"),
    ("ion_M2par", "Ion parallel M₂", "m⁻¹ s⁻²"),
    ("ion_M2perp", "Ion perpendicular M₂", "m⁻¹ s⁻²"),
)


def window(root):
    verify(root, CASE)
    folder = root / CASE.prefix
    paths = [folder / part for part in ("core", "extended")]
    a, b = [json.loads((p / "index.json").read_bytes()) for p in paths]
    ids, times, _ = clock(a, b)
    (target,) = np.flatnonzero(ids == 421)
    if target - 1 not in origins(ids, history=32):
        raise ValueError("Window not eligible in the context scan")
    rows = slice(target - 4, target + 1)
    arrays = [np.load(p / "fields.npy", mmap_mode="r", allow_pickle=False)[rows] for p in paths]
    fields = assemble(*arrays, a | {"frame": ids[rows]}, b | {"frame": ids[rows]})
    with np.load(folder / "core/geometry.npz", allow_pickle=False) as g:
        edges = [g[k] for k in "xyz"]
    for e, n, extent in zip(edges, GRID, (0.12, 0.18426927174562848, 2 * np.pi), strict=True):
        np.testing.assert_allclose(np.diff(e), np.full(n, extent / n), rtol=1e-8)
    np.testing.assert_allclose([edges[0][12], edges[2][8]], [0.04, 0], atol=1e-9)
    # z=0 is the near edge of cell 8, not its center. No binormal averaging.
    return fields[..., 8].astype(np.float64), times[rows] * 1e6


def scale(v, signed):
    if signed:
        # Symmetric, monotonic display transform; retain small signed fluctuations.
        limit = np.max(np.abs(v))
        norm = colors.AsinhNorm(linear_width=limit / 16, vmin=-limit, vmax=limit)
        return "RdBu_r", norm, [limit, limit / 6, 0, -limit / 6, -limit]
    if v.min() <= 0:
        raise ValueError("Nonpositive value in a log-scale panel")
    norm = colors.LogNorm(vmin=v.min(), vmax=v.max())
    return "magma", norm, np.geomspace(v.max(), v.min(), 5)


def tile(fig, page, x, y, w, data, spec, *, bar=False):
    h = w * 2 / 3
    cmap, norm, ticks = spec
    ax = fig.add_axes((x / 1600, 1 - (y + h) / HEIGHT, w / 1600, h / HEIGHT))
    ax.imshow(
        data.T,
        origin="lower",
        aspect="auto",
        cmap=cmap,
        norm=norm,
        extent=(-4, 8, -9.21346, 9.21346),
        interpolation="nearest",
    )
    ax.axvline(0, color=INK, lw=1.6)
    ax.axvline(0, color="white", lw=1.35, ls=(0, (3, 3)))
    ax.set_axis_off()
    if not bar:
        return
    cb = fig.add_axes(((x + w + 14) / 1600, 1 - (y + h) / HEIGHT, 0.009, h / HEIGHT))
    cb.imshow(np.linspace(0, 1, 512)[:, None], origin="lower", cmap=cmap, aspect="auto")
    cb.set_axis_off()
    for value in ticks:
        pos = y + h * (1 - norm(value))
        if abs(value) >= 1e4:
            exponent = int(np.floor(np.log10(abs(value))))
            label = rf"${value / 10**exponent:.1f}\!\times\!10^{{{exponent}}}$"
        else:
            label = f"{value:.0f}"
        text(page, x + w + 38, pos, label, 15, MUTED)
    for fraction, label in [(0, "−4 cm"), (1 / 3, "0"), (1, "+8 cm")]:
        ha = {0: "left", 1: "right"}.get(fraction, "center")
        text(page, x + w * fraction, y + h + 16, label, 15, MUTED, align=ha)


def draw():
    os.umask(0o077)
    fields, times = window(ROOT / "inputs")
    assert fields.shape == (5, 9, 36, 24) and {p[0] for p in PANELS} == set(FIELDS)
    fig, page = canvas(HEIGHT)
    text(page, 55, 39, "GKEYLL    /    TRAINING EXAMPLE    /    RUN 00222", 16, EDGE, True)
    text(
        page,
        1545,
        39,
        "PRIVATE RESEARCH VIEW     •     κ = 1.7     δ = +0.60     1 MW",
        16,
        MUTED,
        True,
        "right",
    )
    text(page, 53, 94, "Four observed frames and the next training target", 42, INK, True)
    text(
        page,
        55,
        141,
        "One 36 × 24 slice near the outer midplane. The forecast uses all 16 slices and all nine fields together.",
        22,
        MUTED,
    )
    line(page, [(55, 169), (1545, 169)])
    text(page, 55, 202, "Electron parallel particle flux", 25, INK, True)
    text(
        page,
        1545,
        202,
        "Same scale across time    /    Blue: negative    ·    White: zero    ·    Red: positive",
        18,
        MUTED,
        align="right",
    )
    series = fields[:, FIELDS.index("elc_M1")]
    shared = scale(series, True)
    for i, t in enumerate(times):
        x = 56 + 291 * i + (60 if i == 4 else 0)
        label = "Target" if i == 4 else f"Input {i + 1}"
        text(page, x, 246, label, 18, BLUE if i == 4 else EDGE, True)
        text(page, x + 264, 246, f"{t:.2f} µs", 18, INK, align="right")
        tile(fig, page, x, 269, 264, series[i], shared)
    page.annotate(
        "",
        (1266, 355),
        (1205, 355),
        arrowprops={"arrowstyle": "-|>", "color": BLUE, "lw": 2, "mutation_scale": 17},
    )
    text(
        page,
        55,
        478,
        "The target is the saved Gkeyll solution, not a model output. Each dashed line marks the last closed flux surface.",
        18,
        MUTED,
    )
    line(page, [(55, 505), (1545, 505)])
    text(page, 55, 544, "All nine channels at the last input", 28, INK, True)
    text(
        page,
        1545,
        544,
        f"Frame 420    /    {times[3]:.2f} µs    /    Slice 9 of 16    /    0° to 22.5°",
        19,
        MUTED,
        align="right",
    )
    text(
        page,
        55,
        581,
        "Horizontal: outward from the confined edge to the scrape-off layer. Vertical: periodic binormal y, −9.21 to +9.21 cm from bottom to top.",
        18,
        MUTED,
    )
    for i, (key, title, unit) in enumerate(PANELS):
        x, y = 55 + (i % 3) * 508, 655 + (i // 3) * 307
        text(page, x, y - 24, title, 19, INK, True)
        text(page, x + 442, y - 24, unit, 16, MUTED, align="right")
        data = fields[3, FIELDS.index(key)]
        spec = shared if key == "elc_M1" else scale(data, key in ("ion_M1", "phi"))
        tile(fig, page, x, y, 337.5, data, spec, bar=True)
    page.add_patch(Rectangle((0, 1534), 1600, 86, fc=INK))
    text(
        page,
        55,
        1560,
        "Physical cell averages before standardization. Density and M₂: logarithmic. Signed fields: symmetric asinh. No clipping or smoothing.",
        18,
        "white",
    )
    text(
        page,
        55,
        1595,
        "A. C. D. Hoffmann et al.   /   Gkeyll TCV Miller scan   /   doi:10.5281/zenodo.20146930   /   doi:10.1088/1741-4326/ae4eff   /   Not for redistribution",
        16,
        "#c2d6e3",
    )
    folder = ROOT / "figures"
    folder.mkdir(mode=0o700, exist_ok=True)
    fig.savefig(folder / "training-example.png", dpi=175)
    plt.close(fig)


if __name__ == "__main__":
    draw()
