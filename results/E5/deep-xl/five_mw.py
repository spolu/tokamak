"""Cold-start separatrix histories for every 5 MW validation case. No new inference."""

import argparse
from pathlib import Path

import numpy as np

from results.E5 import endpoints

from . import compare

ROOT = Path(__file__).parent
MODELS = {"Gkeyll": ("Gkeyll", "#142e4a"), **compare.LABELS}


def intervals(case, frame, revision, traces):
    """All predictions G1 through the last frame, keeping the partial last bin."""
    n = len(frame)
    if n < 501 or not np.array_equal(frame, np.arange(n)) or len(revision) != n:
        raise ValueError("Wrong clock")
    changes = np.flatnonzero(revision[1:] != revision[:-1]) + 1
    if len(changes) != 1 or traces.keys() != MODELS.keys():
        raise ValueError("Unexpected revision or missing model")
    for name in MODELS:
        values = traces[name]
        if values.shape != (n - 1, 2) or not np.isfinite(values).all():
            raise ValueError("Missing density or signed flux")
        for start in range(1, n, 20):
            end = min(start + 19, n - 1)
            density, flux = values[start - 1 : end].mean(axis=0)
            yield {
                "run": case.sid,
                "kappa": case.kappa,
                "delta": case.delta,
                "model": name,
                "first_frame": start,
                "last_frame": end,
                "revision_frame": changes[0],
                "ne": density,
                "exb_turb": flux,
            }


def export(source, ledger, dest):
    import deep_xl as dx
    from forecast import exports
    from freerun import startup_metrics as sm

    from results.E3B.analyze import SITES
    from results.E5.startup.endpoint import verify

    cases = exports.cohort("validation")
    verify(source, ledger, cases, config=dx, revision=compare.PIN, check_inputs=compare.check_pair)
    rows = []
    j = tuple(SITES).index(12)
    cols = [sm.TRACE.index(key) for key in ("ne", "exb_turb")]
    for case in cases:
        if case.power != 5:
            continue
        traces = {}
        for name in compare.LABELS:
            folder = source / name
            info = endpoints.read(folder / "physics" / (case.sid + ".json"))
            terminal = endpoints.read(folder / "selection.json")["terminal"]
            if info["cold"]["failure"] or info["checkpoint_sha256"] != terminal["checkpoint_sha256"]:
                raise ValueError("Incomplete or unmatched cold run")
            with np.load(folder / "metrics" / (case.sid + ".npz"), allow_pickle=False) as z:
                if str(z["sid"]) != case.sid or tuple(z["channels"]) != sm.TRACE:
                    raise ValueError("Wrong case or trace schema")
                if name == compare.A:
                    frame, revision = z["frame"], z["revision"]
                np.testing.assert_array_equal(frame, z["frame"])
                np.testing.assert_array_equal(revision, z["revision"])
                truth = z["truth_trace"][1:, j][:, cols]
                np.testing.assert_array_equal(traces.setdefault("Gkeyll", truth), truth)
                traces[name] = z["cold_trace"][:, j][:, cols]
        rows.extend(intervals(case, frame, revision, traces))
    dest.mkdir(exist_ok=True, parents=True)
    endpoints.write(dest / "five-mw.csv", rows)


def plot(dest):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    rows = endpoints.load(dest, "five-mw")
    ids = sorted({r["run"] for r in rows})
    if ids != ["00047", "00051", "00227", "00255"]:
        raise ValueError("Expected the four 5 MW validation runs")
    ink, gray = "#142e4a", "#425974"
    fig, axes = plt.subplots(2, 4, figsize=(14, 6.7), sharex=True, sharey="row")
    fig.subplots_adjust(left=0.084, right=0.982, bottom=0.18, top=0.77, wspace=0.1, hspace=0.16)
    for sid, (top, bottom) in zip(ids, axes.T, strict=True):
        panel = [r for r in rows if r["run"] == sid]
        case = panel[0]
        top.set_title(
            f"{sid}     κ {case['kappa']}    δ {float(case['delta']):+.2f}",
            color=ink,
            fontsize=11,
            weight="bold",
            loc="left",
            pad=12,
        )
        for ax in (top, bottom):
            ax.axvspan(800, 998, color="#e6eff3")
            ax.axvline(int(case["revision_frame"]) * 2, color=gray, ls=":", lw=1.3)
            ax.grid(axis="y", color="#dce6eb")
            ax.set_axisbelow(True)
            ax.spines[:].set_visible(False)
            ax.tick_params(length=0, pad=5, colors=gray)
        top.axhline(0, color=gray, lw=0.8)
        top.set_yscale("symlog", linthresh=16, linscale=1.6)
        top.set_yticks([0, 5, 10, 15, 30, 60], ["0", "5", "10", "15", "30", "60"])
        bottom.set_yscale("log")
        bottom.set_yticks([0.6, 1, 2, 4, 7], ["0.6", "1", "2", "4", "7"])
        bottom.minorticks_off()
        for name, (_, color) in MODELS.items():
            values = [r for r in panel if r["model"] == name]
            # Native frame spacing is 2 µs: the midpoint in µs is first + last.
            time = [int(r["first_frame"]) + int(r["last_frame"]) for r in values]
            for ax, key, scale in ((top, "exb_turb", 1e20), (bottom, "ne", 1e19)):
                y = np.array([float(r[key]) for r in values]) / scale
                if not len(y) or not np.isfinite(y).all() or (key == "ne" and min(y) <= 0):
                    raise ValueError("Invalid values for plot")
                ax.plot(time, y, color=color, lw=1.7)
        bottom.set_xticks(range(0, 2001, 500))
    axes[0, 0].set_ylabel("Particle flux (10²⁰ m⁻² s⁻¹)", color=ink, labelpad=10)
    axes[1, 0].set_ylabel("Electron density (10¹⁹ m⁻³)", color=ink, labelpad=10)
    fig.text(0.035, 0.924, "Deep XL · Cold starts at 5 MW", size=18, weight="bold", color=ink)
    fig.text(
        0.035,
        0.867,
        "Outboard separatrix   /   Signed turbulent particle flux and mean density   /   40 µs bins",
        color=gray,
        size=11,
    )
    fig.legend(
        handles=[Line2D([], [], label=k, color=c, lw=2.5) for k, c in MODELS.values()],
        loc="upper right",
        bbox_to_anchor=(0.985, 0.973),
        ncols=3,
        frameon=False,
    )
    fig.text(0.53, 0.092, "Simulation age (µs)", ha="center", color=ink, weight="bold")
    fig.text(
        0.53,
        0.035,
        "Shading: 800–998 µs. Dotted: Gkeyll revision change, no network reset. "
        "Log scales for density and flux above 16. Lines end with each simulation.",
        ha="center",
        size=10,
        color=gray,
    )
    fig.savefig(dest / "five-mw.png", dpi=154)
    plt.close(fig)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source", nargs=2, type=Path, metavar=("EVIDENCE", "LEDGER"))
    cli.add_argument("--dest", type=Path, default=ROOT / "physics")
    args = cli.parse_args()
    if args.source:
        export(*args.source, args.dest)
    plot(args.dest)
