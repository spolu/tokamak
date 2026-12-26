# /// script
# requires-python = ">=3.12"
# dependencies = ["matplotlib==3.11.2", "numpy==2.5.5", "typst==0.14.2"]
# ///
"""Rebuild the three-model discussion note from aggregate tables, with no private inputs."""

import argparse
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
E3 = HERE.parents[2] / "E3"
PHYSICS = HERE.parent / "physics"
MODELS = ("mse", "relative", "deep")
IDS = dict(zip(MODELS, ("xxl-1.6m", "relative", "xxl-d12-relative-b8"), strict=True))
G = "gkeyll"
SOURCES = (G, *MODELS)
SHAPES = ((1.2, -0.15), (1.2, 0.15), (1.8, -0.60), (1.8, 0.60))
POWERS = (0.1, 0.5, 1, 5)
SITES = {"edge": 5, "separatrix": 12, "SOL": 26}
SITE_INDEX = np.array(list(SITES.values())) - 1
PROFILE = (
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
CONTRAST = {"ne": 1e-18, "Te": 1, "Ti": 1, "ne_skew": 1, "exb_turb": 1e-20, "exb_skew": 1, "Qe": 1e-3}
INK, SLATE, LIGHT = "#142e4a", "#435e70", "#d2dee5"
STYLE = {
    G: ("Gkeyll", INK, "-"),
    "mse": ("XXL MSE", "#bf5a0b", (0, (1.25, 1.55))),
    "relative": ("XXL Rel. L2", "#ab396b", (0, (4.4, 1.6))),
    "deep": ("Deep XXL", "#008171", "-"),
    "input": ("Input", "#8495a3", (0, (2.5, 1.7))),
}


def rows(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def load():
    raw = rows(HERE / "profiles.csv")
    cases = {(float(r["kappa"]), float(r["delta"]), float(r["power_MW"])): r["run"] for r in raw}
    ids = [cases[k, d, p] for k, d in SHAPES for p in POWERS]
    if len(cases) != len(set(ids)) or len(set(ids)) != 16:
        raise ValueError("Wrong geometry panel")
    lookup = {(r["metric"], r["run"], int(r["cell"])): r for r in raw}
    if len(raw) != len(lookup) or len(raw) != 16 * 34 * 12:
        raise ValueError("Missing or duplicate run, metric or cell")
    x = np.round((np.arange(1, 35) + 0.5) / 3 - 4, 6)
    data = {}
    for key in (*PROFILE, "vr_rms"):
        ordered = [lookup[key, i, j] for i in ids for j in range(1, 35)]
        np.testing.assert_array_equal([float(r["x_cm"]) for r in ordered], np.tile(x, 16))
        data[key] = {
            name: np.array([float(r[name] or "nan") for r in ordered]).reshape(16, 34)
            for name in raw[0]
            if name not in {"run", "kappa", "delta", "power_MW", "cell", "x_cm", "metric"}
        }
        for name in (*SOURCES, "earlier", "input"):
            if not np.isfinite(data[key][name]).all():
                raise ValueError("Incomplete warm profile")
        for name in SOURCES:
            np.testing.assert_array_equal(
                np.isnan(data[key][name + "_se"]), data[key][name + "_short"] == 1
            )
    return ids, x, data


def delta(values):
    """Four powers for each fixed (kappa, |delta|) pair, positive minus negative."""
    v = values.reshape(2, 2, 4, 34)
    return (v[:, 1] - v[:, 0]).reshape(8, 34)


def contrast_rows(data):
    for key in CONTRAST:
        panel = data[key]
        values = {
            k: delta(panel[k]) for k in (G, "earlier", "input", *MODELS, *("cold_" + k for k in MODELS))
        }
        err = np.hypot(*panel[G + "_se"].reshape(2, 2, 4, 34).transpose(1, 0, 2, 3)).reshape(8, 34)
        resolved = (values[G] * values["earlier"] > 0) & (np.abs(values[G]) > 2 * err)
        for i in range(8):
            kappa, d = SHAPES[2 * (i // 4) + 1]
            for j in range(34):
                yield {
                    "kappa": kappa,
                    "abs_delta": d,
                    "power_MW": POWERS[i % 4],
                    "cell": j + 1,
                    "metric": key,
                    "resolved": int(resolved[i, j]),
                    **{k: v[i, j] if np.isfinite(v[i, j]) else None for k, v in values.items()},
                }


def shaping(data, dest):
    records = list(contrast_rows(data))
    with (dest / "shaping.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    result = []
    for key, scale in CONTRAST.items():
        sub = [r for r in records if r["metric"] == key and r["cell"] in SITES.values()]
        b = np.array([r[G] for r in sub])
        resolved = np.array([bool(r["resolved"]) for r in sub])
        if len(sub) != 24:
            raise ValueError("Incomplete shaping panel")
        if key == "Ti" and (not np.all(b > 0) or not all(r["input"] > 0 for r in sub)):
            raise ValueError("Changed ion-temperature contrast signs")
        if key == "exb_turb":
            sep = np.array([r["cell"] == SITES["separatrix"] for r in sub])
            correct = np.array([r["deep"] for r in sub]) * b > 0
            np.testing.assert_array_equal(
                [(b < 0).sum(), correct.sum(), correct[sep].sum(), resolved.sum()], [18, 20, 8, 4]
            )
        row = []
        for name in ("zero", "input", "earlier", *MODELS):
            pred = np.zeros_like(b) if name == "zero" else np.array([r[name] for r in sub])
            mae = np.median(abs(pred - b)) * scale
            sign = np.sign(pred) == np.sign(b)
            text = f"{mae:.3g}"
            if name in MODELS:
                text += f"  ·  {sign.sum()}"
                if key == "exb_turb":
                    print(name, "resolved warm flux signs", sign[resolved].sum(), "/", resolved.sum())
            row.append(text)
        result.append(row)
    return result


def scores(data):
    ref = {
        (r["model"], r["metric"]): r
        for r in rows(PHYSICS / "radial-summary.csv")
        if r["window"] == "warm"
    }
    table = []
    for key in PROFILE:
        row = []
        b = data[key][G]
        for name in ("earlier", *MODELS):
            a = data[key][name]
            rho = np.median([np.corrcoef(u, v)[0, 1] for u, v in zip(a, b, strict=True)])
            err = np.median(abs(a - b).sum(1) / abs(b).sum(1))
            if name in MODELS:
                r = ref[IDS[name], key]
                np.testing.assert_allclose(
                    [rho, err], [float(r["median_rho"]), float(r["median_relative_l1"])], rtol=3e-8
                )
            row.append(f"{rho:.4f}  ·  {err:.1%}")
        table.append(row)
    return table


def factors(ids, data):
    """Verify particle and heat products before and after averaging positive paired ratios."""
    heat = {
        (r["run"], r["site"], r["model"]): [
            float(r[k]) for k in ("Te_rms", "Gammae_rms", "correlation", "Qe")
        ]
        for r in rows(HERE / "heat.csv")
    }
    heat.update(
        {
            (r["run"], r["site"], G): [
                float(r[k]) for k in ("Te_rms_eV", "Gammae_rms_m-2_s-1", "Te_Gammae_corr", "Qe_W_m-2")
            ]
            for r in rows(E3 / "report/heat.csv")
            if r["window"] == "B"
        }
    )
    if len(heat) != 192:
        raise ValueError("Wrong heat-factor support")
    table = []
    for key in ("exb_turb", "Qe"):
        factors = {}
        for m in SOURCES:
            if key == "exb_turb":
                factors[m] = np.stack(
                    [
                        data["ne"][m] * data["ne_rel"][m],
                        data["vr_rms"][m],
                        data["exb_corr"][m],
                        data[key][m],
                    ],
                    axis=-1,
                )[:, SITE_INDEX]
                scale = 1
            else:
                factors[m] = np.array([[heat[i, s, m] for s in SITES] for i in ids])
                scale = 1.5 * 1.602176487e-19
            v = factors[m]
            if not np.all(v > 0):
                raise ValueError("Cannot take geometric means of nonpositive factors")
            np.testing.assert_allclose(v[:, :, 3], data[key][m][:, SITE_INDEX], rtol=3e-8)
            np.testing.assert_allclose(v[:, :, 3], scale * np.prod(v[:, :, :3], axis=2), rtol=3e-8)
        for m in MODELS:
            ratio = factors[m] / factors[G]
            geom = np.exp(np.log(ratio).mean(0))
            np.testing.assert_allclose(geom[:, 3], geom[:, :3].prod(1), rtol=3e-8)
            table.append([f"{v:.3f}" for v in geom[1]])
    return table


def site_scores(data):
    table = []
    for k, j, scale in [
        ("ne_rel", 11, 100),
        ("phi_rel", 11, 100),
        ("ne_skew", 11, 1),
        ("ne_skew", 25, 1),
        ("exb_skew", 25, 1),
        ("exb_turb", 11, 1e-20),
        ("Qe", 11, 1e-3),
    ]:
        d = data[k]
        b = d[G][:, j] * scale
        row = [np.median(b), np.median(abs(d["earlier"][:, j] * scale - b))]
        row.extend(np.median(abs(d[m][:, j] * scale - b)) for m in MODELS)
        table.append([f"{v:.3g}" for v in row])
    return table


def memory(ids):
    rows_ = rows(HERE / "memory.csv")
    by_id = {(r["run"], r["model"], int(r["lead_us"])): float(r["rho"]) for r in rows_}
    if len(by_id) != len(rows_) or len(by_id) != 4800:
        raise ValueError("Wrong lead coverage")
    return {m: np.array([[by_id[i, m, t] for t in range(2, 201, 2)] for i in ids]) for m in MODELS}


def check_headlines(data, ids, corr):
    """Check narrative counts, the same-origin kinetic comparison and the plotted flux ratios."""
    d0 = [
        r
        for r in rows(E3 / "restart-forecast.csv")
        if r["trajectory"] == "d0" and r["state"] == "low" and int(r["lead_us"]) == 32
    ]
    if len(d0) != 1 or round(float(d0[0]["rho"]), 4) != 0.9994:
        raise ValueError("Wrong restart control")
    np.testing.assert_allclose(
        [corr[m][ids.index("00045"), 15] for m in MODELS], [0.013, 0.021, 0.382], atol=0.0005, rtol=0
    )
    for k, expected in [("ne_skew", [524, 522, 527]), ("exb_turb", [544, 540, 543])]:
        y = data[k]
        np.testing.assert_array_equal(
            [np.sum(np.sign(y[m]) == np.sign(y[G])) for m in MODELS], expected
        )
    flux = data["exb_turb"]
    published = rows(PHYSICS / "separatrix.csv")
    for m in MODELS:
        for prefix, window in (("", "warm"), ("cold_", "tail")):
            ref = {
                r["run"]: float(r["ratio"])
                for r in published
                if r["model"] == IDS[m] and r["window"] == window
            }
            np.testing.assert_allclose(
                flux[prefix + m][:, 11] / flux[G][:, 11], [ref[i] for i in ids], rtol=2e-8
            )


def axis(ax):
    ax.spines[["right", "top"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(LIGHT)
    ax.tick_params(length=0, pad=3, colors=SLATE, labelsize=7.6)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#dfe7ed", lw=0.55)
    ax.yaxis.set_major_locator(MaxNLocator(4, steps=[1, 2, 2.5, 5, 10]))


def legend(fig, names, y=0.969):
    handles = [
        Line2D([], [], color=STYLE[n][1], label=STYLE[n][0], ls=STYLE[n][2], lw=1.9) for n in names
    ]
    fig.legend(
        handles=handles,
        ncols=len(names),
        loc="center",
        bbox_to_anchor=(0.53, y),
        frameon=False,
        handlelength=2.5,
        fontsize=8.3,
        handletextpad=0.48,
        columnspacing=1.6,
    )


def line(ax, x, y, name, error=None):
    _, color, ls = STYLE[name]
    if error is not None:
        ax.fill_between(x, y - error, y + error, color=color, alpha=0.105, lw=0)
    ax.plot(x, y, color=color, lw=1.6 if name == G else 1.38, ls=ls, zorder=3)


def save(fig, folder, name):
    fig.savefig(folder / f"{name}.svg", metadata={"Date": None})
    plt.close(fig)


def overview(x, data, folder):
    fig, axes = plt.subplots(1, 3, figsize=(7, 2.45))
    fig.subplots_adjust(left=0.067, right=0.989, bottom=0.20, top=0.755, wspace=0.28)
    legend(fig, SOURCES, 0.95)
    for ax, (k, label, scale) in zip(
        axes,
        [
            ("ne_skew", "Density skewness", 1),
            ("exb_turb", "Particle flux · 10²⁰ m⁻² s⁻¹", 1e-20),
            ("Qe", "Electron heat · kW m⁻²", 1e-3),
        ],
        strict=True,
    ):
        axis(ax)
        ax.set_title(label, weight="bold", fontsize=8.4, pad=6)
        ax.axvline(0, color=SLATE, ls=":", lw=0.8)
        ax.axhline(0, color=LIGHT, lw=0.6)
        for name in SOURCES:
            lo, y, hi = np.quantile(data[k][name] * scale, [0.25, 0.5, 0.75], axis=0)
            if name == G:
                ax.fill_between(x, lo, hi, color=INK, alpha=0.12, lw=0)
            line(ax, x, y, name)
        ax.set(xticks=[-3, 0, 3, 6], xlim=(-3.65, 7.65))
    fig.text(
        0.53,
        0.022,
        "Distance from the separatrix (cm)    /    Scrape-off layer to the right",
        ha="center",
        color=SLATE,
    )
    save(fig, folder, "overview")


MEANS = [("ne", "Density\n10¹⁸ m⁻³", 1e-18), ("Te", "Electron T\neV", 1), ("Ti", "Ion T\neV", 1)]
TURB = [
    ("ne_rel", "Density RMS\n% of mean", 100),
    ("phi_rel", "Potential RMS\n% of ⟨Tₑ⟩ / e", 100),
    ("ne_skew", "Density\nskewness", 1),
    ("exb_turb", "Particle flux\n10²⁰ m⁻² s⁻¹", 1e-20),
]
HEAT = [
    ("exb_corr", "Density–flow\ncorrelation", 1),
    ("exb_skew", "Flux\nskewness", 1),
    ("Qe", "Electron heat\nkW m⁻²", 1e-3),
    ("Qi", "Ion heat\nkW m⁻²", 1e-3),
]


def radial_plot(x, data, folder, kind, panels):
    contrast = kind == "shaping"
    groups = SHAPES[1::2] if contrast else SHAPES
    names = (*SOURCES, "input") if contrast else SOURCES
    height = 0.85 + (1.17 if kind == "means" else 1.06) * len(panels)
    fig, grid = plt.subplots(len(panels), len(groups), figsize=(7, height), sharex=True, sharey="row")
    fig.subplots_adjust(
        left=0.178, right=0.99, top=1 - 0.55 / height, bottom=0.39 / height, wspace=0.10, hspace=0.17
    )
    legend(fig, names, 1 - 0.092 / height)
    for j, (k, d) in enumerate(groups):
        sign = f"±{d:.2f}" if contrast else f"{d:+.2f}".replace("-", "−")
        grid[0, j].set_title(f"κ {k:.1f}   δ {sign}", fontsize=8.6, color=INK, weight="bold", pad=6)
        for i, (metric, title, scale) in enumerate(panels):
            ax = grid[i, j]
            axis(ax)
            ax.axvline(0, ls=":", color="#738999", lw=0.8)
            ax.axhline(0, color="#b7c8d2", lw=0.6)
            if not j:
                ax.set_ylabel(
                    ("Δ " if contrast else "") + title,
                    rotation=0,
                    ha="right",
                    va="center",
                    labelpad=9,
                    fontsize=8.0,
                )
            for name in names:
                values = data[metric][name]
                if contrast:
                    y = delta(values)[4 * j + 2]
                    err = None
                else:
                    y = values[4 * j + 2]
                    err = data[metric][name + "_se"][4 * j + 2] * scale
                line(ax, x, y * scale, name, err)
            ax.set(xticks=[-3, 0, 3, 6], xlim=(-3.65, 7.65))
    fig.text(0.58, 0.018, "Distance from the separatrix (cm)    /    1 MW", ha="center", color=SLATE)
    save(fig, folder, kind)


def flux_plot(data, folder):
    fig, grid = plt.subplots(2, 4, figsize=(7, 3.35), sharex=True, sharey="row")
    fig.subplots_adjust(left=0.116, right=0.985, top=0.835, bottom=0.13, wspace=0.10, hspace=0.18)
    symbols = ("s", "^", "o")
    handles = [
        Line2D([], [], color=STYLE[m][1], label=STYLE[m][0], marker=s, ls="none", ms=5)
        for m, s in zip(MODELS, symbols, strict=True)
    ]
    fig.legend(
        handles=handles,
        ncols=3,
        loc="center",
        bbox_to_anchor=(0.53, 0.964),
        frameon=False,
        handletextpad=0.25,
        columnspacing=1.6,
    )
    for j, (k, d) in enumerate(SHAPES):
        grid[0, j].set_title(
            f"κ {k:.1f}   δ {d:+.2f}".replace("-", "−"), fontsize=8.6, weight="bold", pad=6
        )
        for i, window in enumerate(("", "cold_")):
            ax = grid[i, j]
            axis(ax)
            ax.axhline(1, lw=0.9, color=INK)
            ax.axhline(0.5, lw=0.7, ls=":", color=SLATE)
            if i:
                ax.axhline(0, lw=0.55, color=SLATE)
            if not j:
                ax.set_ylabel(("Cold" if i else "Warm") + " ratio", fontsize=8.0)
            for m, shift, sym in zip(MODELS, (-0.19, 0, 0.19), symbols, strict=True):
                a = data["exb_turb"]
                ratio = (a[window + m][:, 11] / a[G][:, 11]).reshape(4, 4)[j]
                ax.scatter(
                    np.arange(4) + shift,
                    ratio,
                    color=STYLE[m][1],
                    s=18,
                    marker=sym,
                    zorder=3,
                    linewidths=0.4,
                    edgecolors="white",
                )
            ax.set(xticks=range(4), xticklabels=[f"{p:g}" for p in POWERS], xlim=(-0.48, 3.48))
    fig.text(
        0.55,
        0.015,
        "Heating power (MW)    /    1 = Gkeyll    ·    Dotted line = half flux",
        ha="center",
        color=SLATE,
    )
    save(fig, folder, "flux")


def build(dest):
    mpl.rcParams.update(
        {
            "text.color": INK,
            "font.size": 8.3,
            "axes.labelcolor": INK,
            "axes.titlecolor": INK,
            "svg.hashsalt": "tcv-xxl",
            "svg.fonttype": "path",
        }
    )
    dest.mkdir(exist_ok=True, parents=True)
    ids, x, data = load()
    corr = memory(ids)
    check_headlines(data, ids, corr)
    vals = {
        "profiles": scores(data),
        "sites": site_scores(data),
        "shapes": shaping(data, dest),
        "factors": factors(ids, data),
        "memory": [[f"{v:.3f}" for v in corr[m].mean(0)[[0, 3, 7, 15, 31]]] for m in MODELS],
    }
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        (folder / "values.json").write_text(json.dumps(vals, allow_nan=False))
        overview(x, data, folder)
        radial_plot(x, data, folder, "means", MEANS)
        radial_plot(x, data, folder, "turbulence", TURB)
        radial_plot(x, data, folder, "heat", HEAT)
        radial_plot(x, data, folder, "shaping", [*MEANS, TURB[-1]])
        flux_plot(data, folder)
        src = folder / "note.typ"
        src.write_bytes((HERE / "note.typ").read_bytes())
        pdf, warnings = typst.compile_with_warnings(
            src, ignore_system_fonts=True, font_paths=[str(Path(mpl.get_data_path()) / "fonts/ttf")]
        )
        if warnings:
            raise ValueError([str(w) for w in warnings])
        (dest / "TCV-XXL.pdf").write_bytes(pdf)
        print(len(pdf), "bytes · 16 runs · 8 triangularity pairs · 3 models")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", type=Path, default=HERE)
    build(parser.parse_args().dest)
