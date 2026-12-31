"""Per-run M ladder physical diagnostics from the authenticated terminal replay caches."""

from importlib import import_module

import numpy as np
from freerun import hole

from e0.reference import POSITIVE
from results.E5.grid.curves import write

observation = import_module("results.E5.deep-xl.fig11").observation
compare = import_module("results.E5.m-patch.compare")
METRICS = ("ne", "Te", "Ti", "ne_rel", "phi_rel", "vr_rms", "exb_corr", "exb_turb", "Qe", "Qi")
PLOTS = {
    "exb_turb": ("Particle flux  Γ  ·  10²⁰ m⁻² s⁻¹", 1e20),
    "Qe": ("Electron heat  Qₑ  ·  kW/m²", 1e3),
    "Qi": ("Ion heat  Qᵢ  ·  kW/m²", 1e3),
}


def violations(model, record, data, limits):
    """Never merge time windows or count a stopped prefix as a completed screen."""
    cold = data["cold_grid"]
    counts = {"cold": cold}
    for w, info in record["windows"].items():
        n = info["steps"]
        valid = info["validity"]
        if valid is None:
            if n:
                raise ValueError("Missing validity counts")
            counts[w] = np.zeros((0, 6), dtype=int)
            continue
        grid = np.asarray(valid["by_lead_and_x"])
        if grid.shape != (n, 6, 36) or np.any((grid < 0) | (grid > 384)):
            raise ValueError("Per-radius grid counts")
        counts[w] = grid.sum(axis=2)
        np.testing.assert_allclose(counts[w].mean(axis=0) / 13824, valid["fraction"], rtol=1e-13)
        if w == "warm":
            np.testing.assert_array_equal(grid[:, :2], data["stripe_warm_grid_bad"])
        else:
            first = info["start"] - 1
            np.testing.assert_array_equal(counts[w], cold[first : first + 100])
    for w, values in counts.items():
        n = len(values)
        stopped = (record["cold"] if w == "cold" else record["windows"][w])["failure"]
        if not stopped and n != (len(data["frame"]) - 1 if w == "cold" else 100):
            raise ValueError("Incomplete grid screen")
        for field, total, limit in zip(
            POSITIVE, values.sum(axis=0), limits["grid_fraction_limit"], strict=True
        ):
            fraction = total / (13824 * n) if n else None
            yield {
                "model": model,
                "run": record["sid"],
                "window": w,
                "field": field,
                "frames": n,
                "failure": stopped,
                "violations": int(total),
                "fraction": fraction,
                "limit": limit,
                "exceeds": None if stopped else int(fraction > limit),
            }


def separatrix(model, record, data, window, cell):
    """Signed values and uncertainty at the first open cell. Keep every missing estimate."""
    info = record["windows"][window]
    rows = []
    for metric in METRICS:
        row = {
            "model": model,
            "run": record["sid"],
            "window": window,
            "first_frame": info["start"],
            "metric": metric,
        }
        for side in "BC":
            if side == "C" and info["failure"]:
                obs = (None, None, None, None, info["failure"])
            else:
                obs = observation(data, f"{window}_{side}_", metric, cell - 1)
            for suffix, value in zip(("", "_se", "_short", "_drift", "_gap"), obs, strict=True):
                row[side + suffix] = value
        rows.append(row)
    for side in "BC":
        x = {r["metric"]: r[side] for r in rows}
        if x["exb_turb"] is not None:
            flux = x["ne"] * x["ne_rel"] * x["vr_rms"] * x["exb_corr"]
            np.testing.assert_allclose(flux, x["exb_turb"], rtol=1e-12)
    return rows


def dip(model, record, window):
    panel = record["windows"][window]["hole"]
    ref, pred = panel["B"], panel["C"]
    return {
        "model": model,
        "run": record["sid"],
        "window": window,
        "B_H_eV": ref.get("H"),
        "C_H_eV": pred.get("H"),
        "B_hole": ref.get("hole"),
        "C_hole": pred.get("hole"),
        "B_gap": ref["missing"],
        "C_gap": pred["missing"],
        "classification": hole.classify(ref, pred),
    }


def draw(names, cases, windows, rows, dest):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    ink = compare.INK
    colors = {"Gkeyll": "#131e32", **{k: compare.COLORS[k] for k in names}}
    markers = {"Gkeyll": "D", "m222": "o", "m122": "^", "m112": "v", "m111": "s"}
    index = {(r["model"], r["run"], r["window"], r["metric"]): r for r in rows}
    if len(index) != len(rows):
        raise ValueError("Repeated separatrix estimate")
    fig, axes = plt.subplots(3, 3, figsize=(15, 10.2), sharey="col", sharex=True)
    fig.subplots_adjust(left=0.068, right=0.985, bottom=0.131, top=0.827, wspace=0.16, hspace=0.27)
    x = np.arange(len(cases))
    for i, (w, title) in enumerate(windows.items()):
        for j, (metric, (label, scale)) in enumerate(PLOTS.items()):
            ax = axes[i, j]
            for left in (3.5, 11.5):
                ax.axvspan(left, left + 4, color="#f0f4f6", lw=0)
            ax.axhline(0, color="#8094a1", lw=0.9)
            for offset, (name, color) in zip(
                np.linspace(-0.32, 0.32, len(colors)), colors.items(), strict=True
            ):
                model, side = (names[0], "B") if name == "Gkeyll" else (name, "C")
                values = [index[model, c.sid, w, metric][side] for c in cases]
                y = np.array(values, dtype=float) / scale
                ax.scatter(x + offset, y, marker=markers[name], color=color, s=22, zorder=3)
                # Display gaps outside the data plane. A gap must not look like zero flux.
                missing = x[~np.isfinite(y)]
                ax.scatter(
                    missing + offset,
                    np.full(len(missing), -0.044),
                    marker="x",
                    color=color,
                    transform=ax.get_xaxis_transform(),
                    clip_on=False,
                    s=25,
                    linewidths=1.5,
                )
            if i == 0:
                ax.set_title(label, loc="center", family="serif", color=ink, fontsize=14, pad=13)
            ax.text(
                0.01,
                1.02,
                chr(97 + 3 * i + j),
                transform=ax.transAxes,
                color=ink,
                family="serif",
                fontsize=12,
            )
            if j == 0:
                ax.set_ylabel(title, color=ink, fontsize=12)
            ax.set_xlim(-0.6, len(x) - 0.4)
            ax.margins(y=0.085)
            ax.grid(axis="y", color="#dfe6ec", linewidth=0.6)
            ax.set_axisbelow(True)
            ax.set_xticks(x, [c.sid for c in cases], family="monospace", rotation=90)
            ax.tick_params(length=0, labelsize=9, colors=ink, pad=4)
            ax.tick_params(axis="x", pad=13)
            ax.spines[:].set_visible(False)
    fig.text(
        0.044,
        0.944,
        "M patch ladder   /   Signed midplane transport at the separatrix",
        color=ink,
        family="serif",
        fontsize=21,
    )
    legend = [
        Line2D([], [], marker=markers[k], color=v, ls="", label=k if k == "Gkeyll" else "×".join(k[1:]))
        for k, v in colors.items()
    ]
    legend.append(Line2D([], [], marker="x", color=ink, ls="", label="Missing (below axis)"))
    fig.legend(
        handles=legend,
        loc="upper left",
        bbox_to_anchor=(0.038, 0.929),
        frameon=False,
        labelcolor=ink,
        ncol=len(legend),
        fontsize=11,
    )
    fig.text(
        0.055,
        0.029,
        "Each group of four simulations shares a geometry, ordered by power: 0.1, 0.5, 1, 5 MW.   Positive is outward.   Drift and sampling flags retained in transport.csv.",
        color=ink,
        fontsize=10,
    )
    fig.savefig(dest / "transport.png", dpi=160)
    plt.close(fig)


def publish(names, cases, windows, site, grid, holes, dest):
    expected = len(names) * len(cases)
    if (len(site), len(grid), len(holes)) != (
        expected * len(windows) * len(METRICS),
        expected * (len(windows) + 1) * len(POSITIVE),
        expected * len(windows),
    ):
        raise ValueError("Incomplete diagnostic tables")
    write(dest / "transport.csv", site)
    write(dest / "violations.csv", grid)
    write(dest / "holes.csv", holes)
    draw(names, cases, windows, site, dest)
