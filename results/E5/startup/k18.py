"""Track separatrix electron density fluctuations in the eight high-elongation C4 runs."""

import argparse
import json
from pathlib import Path

import numpy as np
from forecast import exports
from freerun import startup_metrics as sm

from results.E3B.analyze import SITES
from results.E5 import endpoints
from results.E5.startup.compare import LABELS, PIN, B

ROOT = Path(__file__).parent
CASES = tuple(c for c in exports.cohort("validation") if c.kappa == 1.8)


def intervals(sid, truth, prediction, invalid, revision):
    n = len(truth)
    if n < 501 or any(len(x) != n - 1 for x in (prediction, invalid)) or len(revision) != n:
        raise ValueError("Mismatched support")
    changes = np.flatnonzero(revision[1:] != revision[:-1]) + 1
    if len(changes) != 1 or not np.isfinite(truth).all() or not np.isfinite(prediction).all():
        raise ValueError("Unexpected revision or nonfinite density amplitude")
    scale = truth[400:500].mean()
    if scale <= 0 or np.min(truth) < 0 or np.min(prediction) < 0:
        raise ValueError("Invalid RMS")
    for first in range(1, n, 20):
        last = min(first + 19, n - 1)
        sl = slice(first - 1, last)
        yield {
            "run": sid,
            "first_frame": first,
            "last_frame": last,
            "revision_frame": changes[0],
            "gkeyll": truth[first : last + 1].mean() / scale,
            "startup": prediction[sl].mean() / scale,
            "nonpositive_ne_samples": int(invalid[sl].sum()),
        }


def export(source, ledger, dest):
    proof = dict(json.loads(line) for line in ledger.read_bytes().splitlines())
    folder = source / B
    for name in ("selection.json", "identity.json"):
        exports.verify_file(folder / name, proof[f"{B}/{name}"])
    identity = endpoints.read(folder / "identity.json")
    if identity["revision"] != PIN or identity["settings"]["run"] != B:
        raise ValueError("Wrong model")
    sha = endpoints.read(folder / "selection.json")["terminal"]["checkpoint_sha256"]
    rows = []
    j, k = tuple(SITES).index(12), sm.TRACE.index("ne_rms")
    for case in CASES:
        sid = case.sid
        for name in (f"metrics/{sid}.npz", f"physics/{sid}.json"):
            exports.verify_file(folder / name, proof[f"{B}/{name}"])
        info = endpoints.read(folder / "physics" / f"{sid}.json")
        if info["checkpoint_sha256"] != sha or info["cold"]["failure"]:
            raise ValueError("Unexpected replay")
        with np.load(folder / "metrics" / f"{sid}.npz", allow_pickle=False) as data:
            if str(data["sid"]) != sid or tuple(data["channels"]) != sm.TRACE:
                raise ValueError("Wrong run or trace channels")
            np.testing.assert_array_equal(data["frame"], np.arange(info["cold"]["steps"] + 1))
            rows.extend(
                intervals(
                    sid,
                    data["truth_trace"][:, j, k],
                    data["cold_trace"][:, j, k],
                    data["cold_mid"][:, 0, j],
                    data["revision"],
                )
            )
    dest.mkdir(exist_ok=True, parents=True)
    endpoints.write(dest / "k18.csv", rows)


def plot(dest):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    rows = endpoints.load(dest, "k18")
    ink, color = "#142e4a", LABELS[B][1]
    fig, axes = plt.subplots(4, 2, figsize=(12.8, 9.5), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.105, right=0.97, top=0.795, bottom=0.155, wspace=0.08, hspace=0.24)
    for case, ax in zip(CASES, axes.T.flat, strict=True):
        values = [r for r in rows if r["run"] == case.sid]
        x = np.array([int(r["first_frame"]) + int(r["last_frame"]) for r in values])
        bad = np.array([int(r["nonpositive_ne_samples"]) > 0 for r in values])
        ax.axvspan(800, 998, color="#e7f1f3")
        ax.axvline(2 * int(values[0]["revision_frame"]), color="#70869a", lw=1, ls=":")
        for name, col in (("gkeyll", ink), ("startup", color)):
            y = np.array([float(r[name]) for r in values])
            if not np.all(np.isfinite(y)) or y.min() < 0 or y.max() > 2.6:
                raise ValueError("Unexpected density RMS range")
            ax.plot(x, y, color=col, lw=2.2)
            if name == "startup" and bad.any():
                ax.scatter(x[bad], y[bad], marker="x", color="#a32136", s=48, zorder=5)
        ax.text(
            0.018,
            0.83,
            f"{case.power:g} MW  ·  {case.sid}",
            transform=ax.transAxes,
            weight="bold",
            color=ink,
        )
        ax.set_ylim(-0.09, 2.65)
        ax.set_xlim(0, 1250)
        ax.set_yticks([0, 1, 2])
        ax.grid(axis="y", color="#d7e1e9")
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=5, colors="#425974")
    for sign, ax in zip(("−", "+"), axes[0], strict=True):
        ax.set_title(f"Triangularity δ = {sign}0.60", loc="left", weight="bold", color=ink, pad=10)
    fig.text(
        0.035,
        0.94,
        "XL C4 · At κ = 1.8 the cold starts diverge by triangularity",
        fontsize=18,
        weight="bold",
        color=ink,
    )
    fig.text(
        0.035,
        0.895,
        "Electron density fluctuations at the separatrix   ·   Each run scaled to its own Gkeyll mean at 800–998 µs",
        color=ink,
        fontsize=11,
    )
    fig.legend(
        handles=[
            Line2D([], [], label=label, color=col, lw=2.5)
            for label, col in (("Gkeyll", ink), ("Startup sampling", color))
        ],
        loc="upper right",
        bbox_to_anchor=(0.985, 0.923),
        frameon=False,
        ncols=2,
    )
    fig.text(
        0.036,
        0.48,
        "Binormal density RMS / reference",
        ha="center",
        va="center",
        rotation=90,
        color=ink,
        weight="bold",
    )
    fig.text(0.53, 0.09, "Simulation age (µs)   ·   40 µs bins", ha="center", color=ink, weight="bold")
    fig.text(
        0.53,
        0.04,
        "Shading: common reference window. Dotted: Gkeyll revision change, no network reset. ×: nonpositive electron density in bin. No clipping.",
        ha="center",
        color=ink,
        fontsize=10,
    )
    fig.savefig(dest / "k18.png", dpi=154)
    plt.close(fig)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source", nargs=2, type=Path, metavar=("EVIDENCE", "FIT_LEDGER"))
    cli.add_argument("--dest", type=Path, default=ROOT / "c4")
    args = cli.parse_args()
    if args.source:
        export(*args.source, args.dest)
    plot(args.dest)
