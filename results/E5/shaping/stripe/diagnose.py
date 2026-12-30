"""E5: diagnose two-cell ion-density deficits using frozen outputs, not clipped maps."""

import csv
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
from frame_clip import CLIP_BYTES
from shaping_grid import grid

POWERS = (0.1, 0.5, 1, 5)


def ratios(ion):
    """Mean of consecutive cells divided by mean of the two outer neighbors."""
    if ion.ndim < 1 or ion.shape[-1] != 36 or not np.isfinite(ion).all():
        raise ValueError("Expected finite radial profiles")
    denom = ion[..., :-3] + ion[..., 3:]
    if not (denom > 0).all():
        raise ValueError("Undefined contrast")
    return (ion[..., 1:-2] + ion[..., 2:-1]) / denom


def sweep(ion):
    r = ratios(ion)
    if r.ndim != 2:
        raise ValueError("Expected one profile per run")
    low = r.min(axis=1)
    if ((r == low[:, None]).sum(axis=1) > 1).any():
        raise ValueError("Ambiguous minimum")
    start = r.argmin(axis=1) + 1
    return low, start


def columns(folder, stem, digest):
    """Mirror the atlas arithmetic mean, not the Jacobian-weighted transport estimator."""
    data = gzip.decompress((folder / (stem + ".bin")).read_bytes())
    if len(data) != CLIP_BYTES or hashlib.sha256(data).hexdigest() != digest:
        raise ValueError("Changed clip")
    a = np.frombuffer(data, dtype="<f4").reshape(9, 100, 24, 36).astype(float)
    ne, ni = a[:2] / 1e18
    return np.stack((ne.mean(1), ni.mean(1), a[8].mean(1), (ne <= 0).sum(1), (ni <= 0).sum(1)))


def cohorts(clips, ends):
    dense, matched, reference, archive = [], [], [], []
    for pt in grid():
        dense.append(clips[pt.sid + "-1000"])
        if pt.kind == "pilot":
            end = ends[pt.original]
            stop = min(end, 1000)
            matched.append(clips[f"{pt.sid}-{stop}"])
            reference.append(clips[f"{pt.original}-{stop}"])
            archive.append(clips[f"{pt.original}-{end}"])
    if [len(a) for a in (dense, matched, reference, archive)] != [1020, 220, 220, 220]:
        raise ValueError("Incomplete cohorts")
    return {
        k: np.stack(a)
        for k, a in zip(
            ("dense", "matched", "Gkeyll matched", "Gkeyll archive"),
            (dense, matched, reference, archive),
            strict=True,
        )
    }


def census(groups):
    for label, z in groups.items():
        ion = z[:, 1].mean(1)
        low, start = sweep(ion)
        for cutoff in (0.25, 0.4, 0.5, 0.6):
            severe = low < cutoff
            yield {
                "panel": label,
                "cutoff": cutoff,
                "runs": len(z),
                "cases": int(severe.sum()),
                "even": int(np.sum(start[severe] % 2 == 0)),
                "at22": int((start[severe] == 22).sum()),
                "lowest": low.min(),
            }


def trace(standardized, mean, std):
    if standardized.shape != (1000, 9, 36, 24, 16):
        raise ValueError("Expected 1,000 model frames")
    ion = standardized[:, 1].astype(float) * std + mean
    cols = ion.mean((2, 3))
    denom = cols[:, 21] + cols[:, 24]
    if not (denom[100:] > 0).all():
        raise ValueError("Nonpositive shoulders after startup")
    bad = ion[:, 22:24] <= 0
    return (
        (cols[100:, 22] + cols[100:, 23]) / denom[100:],
        bad.sum((1, 2, 3)),
        bad[:, :, :, 8].sum((1, 2)),
    )


def first(mask):
    hits = np.flatnonzero(mask[100:])
    return int(hits[0] + 101) if len(hits) else None


def branches(evidence):
    def read(rel):
        return json.loads((evidence / rel).read_bytes())

    for i, t in enumerate((739, 839)):
        for method in ("base", "midpoint", "potential"):
            if method == "potential":
                rows = read(f"response/{i}-bridge.json")["steps"]
            else:
                rows = read(f"early/{i}-{t}-{method}-12.json")
            if len(rows) != 16:
                raise ValueError("Incomplete branch")
            for j, q in enumerate(rows, 1):
                n = q["mean"][1]
                yield {
                    "power_MW": POWERS[i],
                    "history_end": t,
                    "method": method,
                    "lead_us": 2 * j,
                    "n22": n[22],
                    "n23": n[23],
                    "bad_pair": sum(q["invalid"][1][22:24]),
                    "bad_grid": sum(q["invalid"][1]),
                }


def pulses(evidence):
    for i, t in enumerate((739, 839, 739, 739)):
        for col in (22, 23):
            q = json.loads((evidence / f"response/{i}-{col}.json").read_bytes())
            for x in range(21, 25):
                yield {
                    "power_MW": POWERS[i],
                    "history_end": t,
                    "input_x": col,
                    "output_x": x,
                    "phi_gain": q["mean"][1][x],
                    "ion_per_V": q["mean"][0][x],
                }


def swaps(evidence):
    for t in (745, 942):
        for op in ("base", "history", "position", "geometry", "joint", "power", "midpoint"):
            (q,) = json.loads((evidence / f"swap/0-{t}-{op}-12.json").read_bytes())
            n = q["mean"][1]
            yield {
                "history_end": t,
                "method": op,
                "n22": n[22],
                "n23": n[23],
                "n24": n[24],
                "n25": n[25],
                "rms_vs_control": q["rms"],
            }


def save(folder, name, rows):
    rows = list(rows)
    with (folder / (name + ".csv")).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def draw(shot, ref, traces, dense, rows, dest):
    import matplotlib as mpl

    mpl.use("Agg")
    import matplotlib.pyplot as plt

    blue, red, green, gold = "#185572", "#bc471d", "#168274", "#b3842e"
    with mpl.rc_context(
        {
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#8696a0",
            "axes.titlepad": 11,
            "axes.titlesize": 13,
            "legend.frameon": False,
            "font.family": "DejaVu Serif",
        }
    ):
        fig, axes = plt.subplots(2, 2, figsize=(11.7, 7.2), layout="constrained")
        a, b, c, d = axes.flat
        for ax in axes.flat:
            ax.set_axisbelow(True)
            ax.grid(axis="y", color="#d9e3e7", lw=0.6)
        a.set_title("(a)  Electron density at 1,886 µs · midplane", loc="left")
        a.axvspan(21.5, 23.5, color="#f7e7db")
        for name, f, col in [("Gkeyll", ref, blue), ("Deep XL", shot, red)]:
            a.plot(np.arange(16, 31), f[16:31], ".-", color=col, label=name, lw=1.8, ms=6)
        a.set(xlabel="Radial cell (zero-based)", ylabel="Mean $n_e$  [$10^{18}$ m$^{-3}$]", ylim=(0, 7))
        a.legend(loc="lower left")
        b.set_title("(b)  Deepest two-cell ion-density dip by run", loc="left")
        low, x = sweep(dense[:, 1].mean(1))
        hist = np.bincount(x[low < 0.5], minlength=34)
        b.bar(range(1, 34), hist[1:], color=blue, width=0.8)
        for j in np.flatnonzero(hist):
            b.text(j, hist[j] + 2, str(hist[j]), ha="center", fontsize=9)
        b.text(
            0.035,
            0.93,
            "127 of 1,020 below half\n127 start on even cells",
            transform=b.transAxes,
            va="top",
        )
        b.set(
            xlabel="First cell of pair",
            ylabel="Runs",
            xticks=range(2, 34, 2),
            ylim=(0, 106),
            xlim=(0, 34),
        )
        c.set_title("(c)  Same shape · four cold rollouts", loc="left")
        for j, col in zip([2, 3, 1, 0], [blue, green, gold, red], strict=True):
            c.plot(np.arange(101, 1001) * 0.002, traces[j], color=col, label=f"{POWERS[j]} MW", lw=1.4)
        c.axhline(0.5, ls=":", lw=1, color="#586574")
        c.set(
            xlabel="Simulation time [ms]",
            ylabel="Ion pair / shoulders · all y, z",
            xlim=(1.34, 2),
            ylim=(0, 1.18),
        )
        c.legend(
            loc="center right",
            bbox_to_anchor=(0.99, 0.50),
            ncol=2,
            fontsize=9,
            frameon=True,
            facecolor="white",
            edgecolor="white",
            framealpha=1,
        )
        d.set_title("(d)  Change only the potential history once", loc="left")
        for i, col in enumerate((red, "#926017")):
            for op, style in [("base", "-"), ("potential", "--")]:
                subset = [q for q in rows if q["power_MW"] == POWERS[i] and q["method"] == op]
                d.plot(
                    [q["lead_us"] for q in subset],
                    [q["bad_pair"] for q in subset],
                    ls=style,
                    lw=2,
                    color=col,
                    label=f"{POWERS[i]} MW · " + ("original" if op == "base" else "modified"),
                )
        d.set(
            xlabel="Time from branch [µs]",
            ylabel="Nonpositive ion cells / 768",
            ylim=(0, 230),
            xlim=(0, 33),
        )
        d.legend(loc="upper left", fontsize=9)
        fig.savefig(dest, dpi=165)
        plt.close(fig)


def export(clips, ends, pred, scale, evidence, folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    groups = cohorts(clips, ends)
    rows = list(branches(evidence))
    traces = []
    times = []
    for i, power in enumerate(POWERS):
        sid = f"{148 + i:05}"
        z = np.load(pred / (sid + ".npy"), mmap_mode="r", allow_pickle=False)
        r, bad, mid = trace(z, scale["mean"][1] / 1e18, scale["std"][1] / 1e18)
        traces.append(r)
        times.append(
            {
                "power_MW": power,
                "first_pair_nonpositive": first(bad),
                "first_midplane_nonpositive": first(mid),
                "first_below_half": first(np.r_[np.zeros(100, bool), r < 0.5]),
                "frames_below_half": int((r < 0.5).sum()),
                "minimum": r.min(),
                "bad_at_943": bad[942],
            }
        )
    for name, obs in [
        ("census", census(groups)),
        ("onset", times),
        ("feedback", rows),
        ("pulse", pulses(evidence)),
        ("swap", swaps(evidence)),
    ]:
        save(folder, name, obs)
    draw(
        clips["d0592-1000"][0, 42],
        clips["00148-954"][0, 88],
        traces,
        groups["dense"],
        rows,
        folder / "stripe.png",
    )
