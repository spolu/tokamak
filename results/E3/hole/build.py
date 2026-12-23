# /// script
# requires-python = ">=3.12"
# dependencies = ["matplotlib==3.11.2", "numpy==2.5.5", "typst==0.14.2"]
# ///
"""Build the one-page follow-up from the public temperature aggregates only."""

import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib as mpl
import numpy as np
import typst

mpl.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
BLUE, TEAL, ORANGE, INK, SLATE = "#006397", "#0a816a", "#bf5015", "#122d42", "#405c70"
FOCUS, LOW = "00254", "00252"
XL, ORIGINAL, LARGE = "faft-zero-xl-400k", "faft-zero-xl-1m", "faft-zero-l-400k"
LINES = (
    ("B", "Gkeyll", BLUE, "-"),
    (XL, "FAFT XL 400k", TEAL, "--"),
    (ORIGINAL, "FAFT XL 1M", ORANGE, "-."),
)


def rows(name):
    with (HERE / name).open() as stream:
        return list(csv.DictReader(stream))


def measurements():
    records = rows("recovery.csv")
    data = {(r["run"], r["source"]): r for r in records}
    ids = sorted(s for s, m in data if m == "B")
    profiles = rows("profiles.csv")
    curves = {(r["run"], r["source"], int(r["cell"])): r for r in profiles}
    if not (len(data) == len(records) == 88 and len(ids) == 16 and len(curves) == len(profiles) == 266):
        raise ValueError("Wrong support or duplicate rows")
    for (s, m), row in data.items():
        d, h, par, perp = (float(row[k]) for k in ("D", "H", "Hpar", "Hperp"))
        np.testing.assert_allclose(h, (par + 2 * perp) / 3, atol=1e-7)
        if m != "input":
            blocks = [float(row[f"H_block_{i}"]) for i in range(1, 6)]
            np.testing.assert_allclose(h, np.mean(blocks), atol=1e-7)
        if s in (FOCUS, LOW):
            a, b, c = [float(curves[s, m, i]["Ti"]) for i in (5, 10, 15)]
            np.testing.assert_allclose([d, h], [a - b, c - b], atol=2e-7)
    # Match the curves behind the original Figure 2, not a resampled profile.
    for path, sid in (("../fig11.csv", FOCUS), ("../profiles/0.1MW/fig11.csv", LOW)):
        expected = [
            r
            for r in rows(path)
            if r["run"] == sid and r["metric"] == "Ti" and 5 <= int(r["cell"]) <= 23
        ]
        if len(expected) != 57:
            raise ValueError("Missing reference profiles")
        for r in expected:
            source = ORIGINAL if r["window"] == "C" else r["window"]
            np.testing.assert_allclose(
                float(r["value"]), float(curves[sid, source, int(r["cell"])]["Ti"]), rtol=2e-9
            )
    return data, curves, ids


def state(row):
    signs = {row["D_sign"], row["H_sign"]}
    if "negative" in signs:
        return "absent"
    return "present" if signs == {"positive"} else "inconclusive"


def summary(data, curves, ids):
    def errors(m):
        return np.array([abs(float(data[s, m]["H"]) - float(data[s, "B"]["H"])) for s in ids])

    def signed(v):
        return f"{float(v):+.1f}".replace("-", "−")

    table = []
    for m in ("B", "input", LARGE, XL, ORIGINAL):
        a, b = [float(curves[FOCUS, m, j]["Ti"]) for j in (10, 15)]
        row = data[FOCUS, m]
        table.append([f"{a:.1f}", f"{b:.1f}", *[signed(row[k]) for k in ("Hpar", "Hperp", "H")]])
    outcomes = [(state(data[s, "B"]), state(data[s, XL])) for s in ids]
    if (
        state(data[FOCUS, "B"]) != "inconclusive"
        or data[FOCUS, "B"]["H_drift_flag"] != "True"
        or outcomes[ids.index(LOW)] != ("present", "present")
        or outcomes.count(("present", "present")) != 1
        or outcomes.count(("absent", "absent")) != 1
    ):
        raise ValueError("Revisit the interpretation of the window flags")
    return {
        "table": table,
        "train": f"{float(data['00222', 'train-B']['H']):.1f}",
        "low": [signed(data[LOW, m]["H"]) for m in ("B", XL, "input")],
        "median": [f"{np.median(errors(m)):.2f}" for m in (XL, ORIGINAL, "input")],
        "false": outcomes.count(("absent", "present")),
        "uncertain": sum("inconclusive" in r for r in outcomes),
    }


def figure(data, curves, tmp):
    mpl.rcParams.update(
        {
            "font.size": 8.5,
            "text.color": INK,
            "axes.labelcolor": SLATE,
            "svg.hashsalt": "tcv-ion-hole",
            "svg.fonttype": "path",
        }
    )
    fig, grid = plt.subplots(1, 3, figsize=(7.1, 2.48))
    fig.subplots_adjust(left=0.058, right=0.985, top=0.715, bottom=0.2, wspace=0.3)
    for ax, title in zip(
        grid, ("1 MW  ·  ion T (eV)", "1 MW  ·  rebound (eV)", "0.1 MW  ·  ion T (eV)"), strict=True
    ):
        ax.spines[:].set_visible(False)
        ax.grid(axis="y", color="#d9e3e9", lw=0.55)
        ax.set_axisbelow(True)
        ax.tick_params(length=0, pad=2, labelsize=7.6, colors=SLATE)
        ax.set_title(title, fontsize=9.1, weight="bold", loc="left", color=INK, pad=6)
    for ax, sid in ((grid[0], FOCUS), (grid[2], LOW)):
        ax.axvline(0, color=SLATE, ls=":", lw=0.9)
        for m, label, col, style in LINES:
            profile = [curves[sid, m, j] for j in range(5, 24)]
            x, y = [[float(r[key]) for r in profile] for key in ("x_cm", "Ti")]
            ax.plot(
                x, y, color=col, label=label, ls=style, lw=1.65, marker="o", markevery=[5, 10], ms=3.7
            )
        ax.set_xlabel("From separatrix (cm)", labelpad=4)
        ax.set_xticks([-2, 0, 2, 4])
        ax.set_xlim(-2.28, 4.05)
    ax = grid[1]
    ax.axhline(0, color=SLATE, lw=0.65)
    for m, _, col, style in LINES:
        values = [float(data[FOCUS, m][f"H_block_{i}"]) for i in range(1, 6)]
        ax.plot(np.arange(20, 200, 40), values, color=col, ls=style, lw=1.65, marker="o", ms=3.7)
    ax.set_xticks([20, 60, 100, 140, 180])
    ax.set_xlabel("Block midpoint (µs)", labelpad=4)
    ax.set_ylim(-4, 25)
    fig.legend(
        *grid[0].get_legend_handles_labels(), loc="upper center", ncols=3, frameon=False, handlelength=3
    )
    fig.savefig(tmp / "hole.svg", metadata={"Date": None})
    fig.savefig(HERE / "hole.png", dpi=240)
    plt.close(fig)


def build():
    data, curves, ids = measurements()
    with TemporaryDirectory() as folder:
        tmp = Path(folder)
        (tmp / "values.json").write_text(json.dumps(summary(data, curves, ids)))
        figure(data, curves, tmp)
        src = tmp / "note.typ"
        src.write_bytes((HERE / "note.typ").read_bytes())
        pdf, warnings = typst.compile_with_warnings(
            src, ignore_system_fonts=True, font_paths=[str(Path(mpl.get_data_path()) / "fonts/ttf")]
        )
        if warnings:
            raise ValueError([str(w) for w in warnings])
        (HERE / "ion-temperature-hole.pdf").write_bytes(pdf)


if __name__ == "__main__":
    build()
