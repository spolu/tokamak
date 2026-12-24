"""E4b and E5: matched triangularity pairs, using published endpoint tables only."""

import csv
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
E5 = HERE.parent / "E5/physics"
MODELS = (
    ("XL 400k", "train32", HERE, "trained"),
    ("XL 1.6M", "train220", E5, "xl"),
    ("XXL 1.6M", "train220", E5, "xxl"),
)
SIGN = (("Negative δ", "#007f83"), ("Positive δ", "#bd4b13"))
PANELS = (
    ("edge", "ne_rms", "Edge · density fluctuation RMS"),
    ("edge", "ne", "Edge · mean density"),
    ("separatrix", "exb_turb", "Separatrix · turbulent flux"),
)
WINDOWS = ("age", "tail", "warm")
FIELDS = ("ne", "ne_rel", "vr_rms", "exb_corr", "exb_turb")


def load(root, table):
    with (root / f"{table}.csv").open() as f:
        yield from csv.DictReader(f)


def pairs(profiles):
    """Row order is (κ, |δ|, power), then negative and positive δ within each pair."""
    matched = {}
    for r in profiles:
        k, d, p = (float(r[key]) for key in ("kappa", "delta", "power_MW"))
        key = (k, abs(d), p)
        sides = matched.setdefault(key, {})
        if d == 0 or sides.setdefault(d > 0, r["run"]) != r["run"]:
            raise ValueError("Duplicate or unsigned shape")
    if len(matched) != 8 or any(len(side) != 2 for side in matched.values()):
        raise ValueError("Expected eight complete triangularity pairs")
    ids = tuple(matched[k][sign] for k in sorted(matched) for sign in (False, True))
    if len(set(ids)) != 16:
        raise ValueError("Run assigned to multiple shapes")
    return sorted(matched), ids


def blocks(traces, ids, model):
    """Return [diagnostic, pair, sign, block]. Each block spans ten complete 20 µs bins."""
    values = np.full((len(PANELS), len(ids), 50), np.nan)
    for row in traces:
        if row["model"] != model:
            continue
        run = ids.index(row["run"])
        time = int(row["end_us"])
        if time not in range(20, 1001, 20):
            raise ValueError("Unexpected time bin")
        for j, (site, field, _) in enumerate(PANELS):
            if row["site"] == site:
                idx = j, run, time // 20 - 1
                if not np.isnan(values[idx]):
                    raise ValueError("Duplicate trace bin")
                values[idx] = float(row[field])
    if not np.isfinite(values).all():
        raise ValueError("Incomplete trace panel")
    return values.reshape(len(PANELS), 8, 2, 5, 10)


def factors(profiles, ids, model):
    """Joint binormal/time estimates, distinct from the snapshot-centered traces."""
    values = np.full((len(WINDOWS), len(ids), len(FIELDS)), np.nan)
    for row in profiles:
        idx = WINDOWS.index(row["window"]), ids.index(row["run"]), FIELDS.index(row["metric"])
        if row["cell"] != "12" or not np.isnan(values[idx]):
            raise ValueError("Unmatched separatrix sample")
        values[idx] = float(row[model])
    if not np.isfinite(values).all():
        raise ValueError("Incomplete separatrix panel")
    ne, relative, velocity, correlation, flux = values.T.reshape(len(FIELDS), 8, 2, len(WINDOWS))
    density = ne * relative
    np.testing.assert_allclose(density * velocity * correlation, flux, rtol=2e-8)
    return density, velocity, correlation, flux


def summarize(label, cohort, truth, prediction):
    density, velocity, corr, flux = prediction
    ref_density, ref_velocity, ref_corr, ref_flux = truth
    if np.any(ref_flux <= 0) or np.any(ref_density <= 0) or np.any(ref_velocity <= 0):
        raise ValueError("Expected positive reference flux and RMS amplitudes")
    for j, window in enumerate(WINDOWS):
        for i, sign in enumerate(("negative", "positive")):
            s = (slice(None), i, j)
            ratio = flux[s] / ref_flux[s]
            yield {
                "model": label,
                "training": cohort,
                "window": window,
                "delta": sign,
                "runs": len(ratio),
                "at_least_half": int((ratio >= 0.5).sum()),
                "overshoot": int((ratio > 1).sum()),
                "inward": int((ratio < 0).sum()),
                "median_flux_ratio": np.median(ratio),
                "median_absolute_relative_error": np.median(abs(ratio - 1)),
                "median_density_rms_ratio": np.median(density[s] / ref_density[s]),
                "median_velocity_rms_ratio": np.median(velocity[s] / ref_velocity[s]),
                "median_correlation": np.median(corr[s]),
                "median_reference_correlation": np.median(ref_corr[s]),
            }


def compare():
    # The E5 physics directory contains endpoints, not training monitors or the long XL fit.
    if {r["model"] for r in load(E5, "forecasts")} != {"xl-1.6m", "xxl-1.6m"}:
        raise ValueError("Unexpected E5 endpoints")
    panels, summary = [], []
    for label, cohort, root, model in MODELS:
        profiles = [
            r for r in load(root, "profiles") if r["site"] == "separatrix" and r["metric"] in FIELDS
        ]
        keys, ids = pairs(profiles)
        traces = list(load(root, "traces"))
        truth = blocks(traces, ids, "truth")
        reference = factors(profiles, ids, "B")
        if not panels:
            roster, trace_ref, profile_ref = (keys, ids), truth, reference
        else:
            if (keys, ids) != roster:
                raise ValueError("Changed validation pairs")
            np.testing.assert_array_equal(truth, trace_ref)
            np.testing.assert_array_equal(reference, profile_ref)
        denominator = truth.mean(axis=-1)
        if np.any(denominator <= 0):
            raise ValueError("Nonpositive trace reference")
        panels.append(blocks(traces, ids, model).mean(axis=-1) / denominator)
        summary.extend(summarize(label, cohort, reference, factors(profiles, ids, model)))
    return np.stack(panels), summary


def plot(data):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    ink, soft = "#172f47", "#52677a"
    fig, grid = plt.subplots(3, 3, figsize=(14.5, 10.1), sharey=True, sharex=True)
    fig.subplots_adjust(left=0.16, right=0.982, bottom=0.112, top=0.805, wspace=0.07, hspace=0.15)
    fig.text(
        0.024,
        0.943,
        "Positive triangularity: both 1.6M fits sustain transport, but overshoot",
        size=19,
        color=ink,
        weight="bold",
    )
    fig.text(
        0.024,
        0.904,
        "From frame zero   /   percentage of the same Gkeyll run   /   dashed line = agreement   /   16 validation simulations",
        size=11,
        color=soft,
    )
    handles = [Line2D([], [], color=color, marker="o", lw=2.3, label=label) for label, color in SIGN]
    fig.legend(handles=handles, loc="center left", bbox_to_anchor=(0.017, 0.864), ncol=2, frameon=False)
    fig.text(
        0.27,
        0.858,
        "Lines: medians   ·   Each thin segment pairs runs at fixed κ, |δ| and heating power",
        color=soft,
        size=10,
    )
    for row, (axes, model, series) in enumerate(zip(grid, MODELS, 100 * data, strict=True)):
        y = axes[0].get_position().y0 + axes[0].get_position().height / 2
        fig.text(0.024, y + 0.012, model[0], size=12, weight="bold", color=ink)
        fig.text(0.024, y - 0.013, model[1], size=10, color=soft)
        for ax, block, (_, _, title) in zip(axes, series, PANELS, strict=True):
            if row == 0:
                ax.set_title(title, fontsize=11, weight="bold", color=ink, pad=10)
            ax.spines[:].set_visible(False)
            ax.set_axisbelow(True)
            ax.grid(axis="y", color="#e4eaef")
            ax.axhline(100, ls="--", color="#657e90", lw=1.1)
            ax.axhline(0, color="#9eb4c2", lw=0.8)
            ax.tick_params(length=0, pad=6, colors=soft)
            ax.set_yticks(range(0, 201, 50), [f"{v}%" for v in range(0, 201, 50)])
            ax.set_xticks(range(5), ["200", "400", "600", "800", "1000"])
            ax.set_xlim(-0.4, 4.4)
            ax.set_ylim(min(-10, data.min() * 100 - 5), max(210, data.max() * 100 + 5))
            for t in range(5):
                ax.plot([t - 0.12, t + 0.12], block[:, :, t].T, color="#afbdc7", lw=0.95, alpha=0.7)
            for i, (_, color) in enumerate(SIGN):
                x = np.arange(5) + (0.12 if i else -0.12)
                ax.plot(x, block[:, i].T, ".", ms=5, alpha=0.65, color=color)
                ax.plot(x, np.median(block[:, i], axis=0), "o-", ms=6, lw=2.5, color=color)
    fig.text(0.565, 0.055, "Simulation age at end of block (µs)", ha="center", color=ink, size=11)
    fig.text(
        0.024,
        0.013,
        "RMS and flux use snapshot-centered fluctuations. Ratios compare 200 µs block means. Both signs share the same times; points are offset for clarity.",
        color=soft,
        size=10,
    )
    fig.savefig(HERE / "triangularity.png", dpi=160, bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)


if __name__ == "__main__":
    data, rows = compare()
    plot(data)
    with (HERE / "triangularity.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {k: f"{v:.9g}" if isinstance(v, np.floating) else v for k, v in row.items()}
            )
