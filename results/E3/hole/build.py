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
E5 = HERE.parents[1] / "E5/physics"
NEW_XL, XXL, DEEP = "xl-1.6m", "xxl-1.6m", "dxl-mse"
DEEP_INPUT = "eight-inputs"
LINES = (
    ("B", "Gkeyll", BLUE, "-"),
    (ORIGINAL, "XL 1M · Fig. 2", "#717682", ":"),
    (NEW_XL, "XL 1.6M", TEAL, "--"),
    (XXL, "XXL 1.6M", ORANGE, "-."),
    (DEEP, "Deep XL MSE 3.2M", "#853789", "-"),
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
    cold = add_e5(data, curves, ids)
    return data, curves, ids, cold


def add_e5(data, curves, ids):
    """Match target windows, not the four- and eight-frame warm histories."""
    sources = ((E5, {NEW_XL: "xl", XXL: "xxl"}), (HERE / "deep", {DEEP: "mse"}))
    models = (NEW_XL, XXL, DEEP)
    records = [
        r
        for folder, columns in sources
        for r in rows(folder / "holes.csv")
        if r["model"] in columns and r["window"] in ("warm", "tail")
    ]
    panel = {(r["run"], r["model"], r["window"], r["source"]): r for r in records}
    if (
        len(records) != len(panel)
        or len(panel) != len(ids) * len(models) * 2 * 4
        or any(r["missing"] for r in records)
    ):
        raise ValueError("Missing or duplicate E5 hole observations")
    cold = {}
    for sid in ids:
        for model in models:
            for window, dest in (("warm", data), ("tail", cold)):
                for src in ("A", "B", "I"):
                    record = panel[sid, model, window, src]
                    if src == "I" and window == "warm" and model == DEEP:
                        # The eight real inputs have a different mean from the four-frame reference.
                        if record["first_frame"] != panel[sid, model, window, "B"]["first_frame"]:
                            raise ValueError("Mismatched Deep XL input window")
                        data[sid, DEEP_INPUT] = record
                        continue
                    if src == "I" and window == "tail":
                        # Cold models hold only the initial state.
                        if record["H"] != panel[sid, NEW_XL, "tail", "I"]["H"]:
                            raise ValueError("Mismatched cold inputs")
                        cold[sid, "input"] = record
                        continue
                    ref = data[sid, "input" if src == "I" else src]
                    keys = ("kappa", "delta", "power_MW", "D", "H", "Hpar", "Hperp")
                    if src != "I":
                        keys += tuple(f"H_block_{i}" for i in range(1, 6))
                    np.testing.assert_allclose(
                        [float(record[k]) for k in keys],
                        [float(ref[k]) for k in keys],
                        rtol=1e-8,
                        atol=1e-7,
                    )
                pred = panel[sid, model, window, "C"]
                target = panel[sid, model, window, "B"]
                if (
                    pred["first_frame"] != target["first_frame"]
                    or target["first_frame"] != panel[sid, NEW_XL, "warm", "B"]["first_frame"]
                    or state(data[sid, "B"]) != target["hole"]
                    or state(pred) != pred["hole"]
                ):
                    raise ValueError("E5 start or classification changed")
                h = float(pred["H"])
                np.testing.assert_allclose(
                    [
                        float(pred["outside"]) - float(pred["inside"]),
                        (float(pred["Hpar"]) + 2 * float(pred["Hperp"])) / 3,
                        np.mean([float(pred[f"H_block_{i}"]) for i in range(1, 6)]),
                    ],
                    h,
                    atol=2e-6,
                )
                dest[sid, model] = pred
    for folder, columns in sources:
        plots = columns | ({DEEP_INPUT: "input"} if DEEP in columns else {})
        for r in rows(folder / "profiles.csv"):
            sid, i = r["run"], int(r["cell"])
            if (
                r["window"] != "warm"
                or r["metric"] != "Ti"
                or sid not in (FOCUS, LOW)
                or not 5 <= i <= 23
            ):
                continue
            ref = curves[sid, "B", i]
            for k in ("B", "x_cm"):
                np.testing.assert_allclose(float(r[k]), float(ref["Ti" if k == "B" else k]), atol=2e-6)
            for model, column in plots.items():
                if (sid, model, i) in curves or not np.isfinite(float(r[column])):
                    raise ValueError("Duplicate or missing Ti")
                curves[sid, model, i] = {"x_cm": r["x_cm"], "Ti": r[column]}
    for sid in (FOCUS, LOW):
        for model in (*models, DEEP_INPUT):
            a, b, c = [float(curves[sid, model, i]["Ti"]) for i in (5, 10, 15)]
            np.testing.assert_allclose(
                [a - b, b, c],
                [float(data[sid, model][k]) for k in ("D", "inside", "outside")],
                atol=2e-6,
            )
    return cold


def state(row):
    signs = {row["D_sign"], row["H_sign"]}
    if "negative" in signs:
        return "absent"
    return "present" if signs == {"positive"} else "inconclusive"


def summary(data, curves, ids, cold):
    def errors(m):
        return np.array([abs(float(data[s, m]["H"]) - float(data[s, "B"]["H"])) for s in ids])

    def signed(v):
        return f"{float(v):+.1f}".replace("-", "−")

    table = []
    for m in ("B", "input", LARGE, XL, ORIGINAL, NEW_XL, XXL, DEEP_INPUT, DEEP):
        a, b = [float(curves[FOCUS, m, j]["Ti"]) for j in (10, 15)]
        row = data[FOCUS, m]
        table.append([f"{a:.1f}", f"{b:.1f}", *[signed(row[k]) for k in ("Hpar", "Hperp", "H")]])
    if (
        state(data[FOCUS, "B"]) != "inconclusive"
        or data[FOCUS, "B"]["H_drift_flag"] != "True"
        or any(state(data[LOW, m]) != "present" for m in ("B", NEW_XL, XXL))
        or state(cold[LOW, XXL]) != "present"
        or state(cold[LOW, NEW_XL]) != "inconclusive"
        or any(
            panel[LOW, DEEP]["H_sign"] != "positive" or panel[LOW, DEEP]["D_drift_flag"] != "True"
            for panel in (data, cold)
        )
    ):
        raise ValueError("Revisit the interpretation of the window flags")
    return {
        "table": table,
        "low": [f"{float(data[LOW, m]['H']):.2f}" for m in ("B", NEW_XL, XXL, DEEP)],
        "deep_cold": f"{float(cold[LOW, DEEP]['H']):.2f}",
        "cold": f"{float(cold[LOW, XXL]['H']):.2f}",
        "median": [f"{np.median(errors(m)):.2f}" for m in (NEW_XL, XXL, DEEP, DEEP_INPUT)],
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
    fig, grid = plt.subplots(2, 2, figsize=(7.1, 3.48))
    fig.subplots_adjust(left=0.066, right=0.98, top=0.81, bottom=0.14, wspace=0.19, hspace=0.44)
    titles = (
        f"{power} MW  ·  {what} (eV)" for power in (1, 0.1) for what in ("Ion temperature", "Rebound")
    )
    for ax, title in zip(grid.flat, titles, strict=True):
        ax.spines[:].set_visible(False)
        ax.grid(axis="y", color="#d9e3e9", lw=0.55)
        ax.set_axisbelow(True)
        ax.tick_params(length=0, pad=2, labelsize=7.6, colors=SLATE)
        ax.set_title(title, fontsize=9.1, weight="bold", loc="left", color=INK, pad=6)
    for (profile, blocks), sid in zip(grid, (FOCUS, LOW), strict=True):
        profile.axvline(0, color=SLATE, ls=":", lw=0.9)
        for m, label, col, style in LINES:
            points = [curves[sid, m, j] for j in range(5, 24)]
            x, y = [[float(r[key]) for r in points] for key in ("x_cm", "Ti")]
            opts = {
                "color": col,
                "ls": style,
                "lw": 1.5,
                "marker": "D" if m == DEEP else "o",
                "ms": 3.4,
            }
            profile.plot(x, y, label=label, markevery=[5, 10], **opts)
            values = [float(data[sid, m][f"H_block_{i}"]) for i in range(1, 6)]
            blocks.plot(np.arange(20, 200, 40), values, **opts)
        profile.set_xticks([-2, -1, 0, 1, 2, 3, 4])
        profile.set_xlim(-2.28, 4.05)
        blocks.set_xticks([20, 60, 100, 140, 180])
        blocks.axhline(0, color=SLATE, lw=0.65)
        blocks.set_ylim((-4, 25) if sid == FOCUS else (0, 17))
    grid[1, 0].set_xlabel("Distance from separatrix (cm)", labelpad=3)
    grid[1, 1].set_xlabel("Block midpoint (µs)", labelpad=3)
    fig.legend(
        *grid[0, 0].get_legend_handles_labels(),
        loc="upper center",
        ncols=5,
        frameon=False,
        handlelength=2.35,
        columnspacing=1.25,
    )
    fig.savefig(tmp / "hole.svg", metadata={"Date": None})
    fig.savefig(HERE / "hole.png", dpi=240)
    plt.close(fig)


def build():
    data, curves, ids, cold = measurements()
    with TemporaryDirectory() as folder:
        tmp = Path(folder)
        (tmp / "values.json").write_text(json.dumps(summary(data, curves, ids, cold)))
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
