"""Join verified terminal XXL comparisons. No checkpoint selection or inference."""

import argparse
from pathlib import Path

from results.E5 import endpoints
from results.E5.norms.curves import CONTROL, STYLES

# Use the original reference tables, not a control estimated from any new fit.
TABLES = {
    "summary": (endpoints.DEST, ("window",)),
    "radial-summary": (endpoints.DEST, ("window", "metric")),
    "separatrix": (endpoints.DEST, ("window", "run")),
    "correction": (endpoints.DEST, ("run",)),
    "violations": (endpoints.SHORT, ("window", "run", "field")),
    "screen": (endpoints.SHORT, ()),
    "power": (endpoints.SHORT, ("site", "metric")),
}


def rows(source, table):
    for r in endpoints.load(source, table):
        if table != "power" or (r["group"] == "all" and r["train_p90_abs_log"]):
            yield r


def reference(table):
    return [r for r in rows(TABLES[table][0], table) if r["model"] in (CONTROL, "Gkeyll")]


def paired(source, table, model):
    """Reject changed control values and missing, duplicate or unpaired observations."""
    ref = reference(table)
    data = list(rows(source, table))
    if [r for r in data if r["model"] != model] != ref:
        raise ValueError(f"Changed control: {table}")
    new = [r for r in data if r["model"] == model]
    keys = TABLES[table][1]
    expected = {tuple(r[k] for k in keys) for r in ref if r["model"] == CONTROL}
    if len(new) != len(expected) or {tuple(r[k] for k in keys) for r in new} != expected:
        raise ValueError(f"Unmatched support: {table}")
    return new


def shaping(source, tag):
    """Compare signs on each pair's shared support. No median on incomplete data."""
    expected = {(r["window"], r["metric"]) for r in reference("radial-summary")}
    for r in endpoints.load(source, "contrast-errors"):
        if (r["site"], r["kappa"]) != ("pooled", "both"):
            continue
        key = r["window"], r["metric"]
        support, resolved = int(r["support"]), int(r["resolved"])
        if key not in expected or int(r["total"]) != 24 or not 0 <= resolved <= support <= 24:
            raise ValueError("Invalid shaping comparison")
        expected.remove(key)
        result = {
            "model": tag,
            "window": key[0],
            "metric": key[1],
            "total": 24,
            "support": support,
            "resolved": resolved,
        }
        for name, prefix in (("xxl", "control_"), (tag, "")):
            sign, strong = (int(r[f"{name}_{k}"]) for k in ("sign", "resolved_sign"))
            if not (0 <= strong <= resolved and 0 <= sign - strong <= support - resolved):
                raise ValueError("Invalid contrast sign counts")
            result[prefix + "sign"] = sign
            result[prefix + "resolved_sign"] = strong
            result[prefix + "error_median"] = r[name + "_error_median"] if support == 24 else None
        yield result
    if expected:
        raise ValueError("Missing shaping comparisons")


def export(sources, dest):
    """Accept only completed loss pairs. Never duplicate the MSE or Gkeyll reference."""
    by_model = {}
    for source in sources:
        (model,) = [r["model"] for r in endpoints.load(source, "screen") if r["model"] != CONTROL]
        if model not in STYLES or model == "mse" or model in by_model:
            raise ValueError("Unknown or duplicate norm")
        by_model[model] = source
    if not by_model:
        raise ValueError("No completed comparisons")
    result = {table: reference(table) for table in TABLES}
    result["shaping"] = []
    for name in STYLES:
        if name not in by_model:
            continue
        source = by_model[name]
        for table in TABLES:
            result[table].extend(paired(source, table, name))
        result["shaping"].extend(shaping(source, name))
    dest.mkdir(exist_ok=False, parents=True)
    for table, records in result.items():
        endpoints.write(dest / f"{table}.csv", records)


def plot(dest, *, names=None, heading="XXL 1.6M · Turbulent particle flux at the separatrix"):
    """Signed separatrix flux as a percentage of the same case's final Gkeyll window."""
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.colors import LinearSegmentedColormap, Normalize

    records = endpoints.load(dest, "separatrix")
    if names is None:
        names = {CONTROL: "MSE", "rmse": "RMSE", "mae": "MAE", "relative": "Rel. L2"}
    ids = sorted({r["run"] for r in records})
    models = [k for k in names if any(r["model"] == k for r in records)]
    colors = LinearSegmentedColormap.from_list("flux", ["#155583", "#f6f7f9", "#a54612"])
    norm = Normalize(0, 200, clip=True)
    ink = "#172f47"
    fig, axes = plt.subplots(1, 2, figsize=(5 + 2.25 * len(models), 8.6))
    fig.subplots_adjust(left=0.105, right=0.975, top=0.807, bottom=0.146, wspace=0.24)
    fig.text(
        0.035,
        0.949,
        heading,
        size=16,
        color=ink,
        weight="bold",
    )
    fig.text(
        0.035,
        0.912,
        "Final 100 predictions · % of Gkeyll in the same window · 100% matches the reference",
        color=ink,
        size=10,
    )
    for ax, (window, title) in zip(
        axes, (("tail", "Cold · from frame zero"), ("warm", "Warm · from four frames")), strict=True
    ):
        rows = [r for r in records if r["window"] == window and r["model"] in models]
        lookup = {(r["run"], r["model"]): float(r["ratio"]) for r in rows}
        if len(lookup) != len(rows) or len(lookup) != 16 * len(models) or len(ids) != 16:
            raise ValueError("Unmatched separatrix support")
        values = 100 * np.array([[lookup[sid, m] for m in models] for sid in ids])
        if not np.isfinite(values).all():
            raise ValueError("Missing separatrix flux")
        values = np.vstack((values, np.median(values, axis=0)))
        ax.imshow(values, aspect="auto", cmap=colors, norm=norm, interpolation="nearest")
        ax.set_title(title, fontsize=12, weight="bold", color=ink, pad=31)
        ax.set_xticks(range(len(models)), [names[m] for m in models])
        ax.xaxis.tick_top()
        ax.set_yticks(range(17), ids + ["Median"])
        ax.tick_params(length=0, pad=6, labelsize=10, colors=ink)
        ax.get_yticklabels()[-1].set_weight("bold")
        ax.set_frame_on(False)
        ax.hlines(15.5, -0.5, len(models) - 0.5, color="white", lw=3)
        for (i, j), x in np.ndenumerate(values):
            ax.text(
                j,
                i,
                f"{x:.1f}%",
                ha="center",
                va="center",
                fontsize=10,
                weight="bold" if i == 16 else "normal",
                color=ink if 43 <= x <= 158 else "white",
            )
    cax = fig.add_axes((0.31, 0.093, 0.4, 0.015))
    bar = fig.colorbar(axes[0].images[0], cax=cax, orientation="horizontal", extend="both")
    bar.set_ticks([0, 50, 100, 150, 200], labels=["0%", "50%", "100%", "150%", "200%"])
    bar.outline.set_visible(False)
    cax.tick_params(length=0, labelsize=9, colors=ink)
    fig.text(
        0.5,
        0.027,
        "Negative values indicate inward flux. Colors saturate outside 0–200%; labels show the signed ratios.",
        ha="center",
        color=ink,
        size=9,
    )
    fig.savefig(dest / "flux.png", dpi=175, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", type=Path, nargs="+")
    parser.add_argument("--dest", type=Path, required=True)
    parser.add_argument("--plot", action="store_true", help="Plot the verified separatrix table")
    args = parser.parse_args()
    if args.sources:
        export(args.sources, args.dest)
    elif not args.plot:
        parser.error("Provide --sources or --plot")
    if args.plot:
        plot(args.dest)
