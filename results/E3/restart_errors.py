"""E3-2b: audit all clocks and split matched DG/replay errors, including the origin."""

import argparse
import csv
from itertools import combinations
from pathlib import Path

import numpy as np
from forecast.exports import digest, verify_file
from forecast.panels import SCALE_FILE, SCALE_PIN
from freerun import continuation, inputs, twins

from .restart_correlations import FIELDS, HERE, PANEL, N, load_json, reference, restart


def audit(folder, branch, meta, times):
    marker = load_json(folder / "complete.json")
    if len(marker["files"]) != 37 or digest(folder / "worker.log") != marker["log_sha256"]:
        raise ValueError("Bad branch inventory")
    for key, obj in marker["files"].items():
        verify_file(folder / key, {"bytes": obj["size"], "sha256": obj["sha256"]})
    report = load_json(folder / "report.json")
    records = report["records"]
    if (
        (report["sid"], report["branch"], report["job"], report["status"])
        != (meta["sid"], branch, marker["job"], "complete")
        or len(records) != N
        or not np.array_equal(report["times_s"], times)
    ):
        raise ValueError("Wrong solver report")
    log = (folder / branch / "solver.log").read_bytes()
    now = times[0]
    lead = steps = caps = 0
    for line in log.decode().splitlines():
        if line.startswith("TWIN step "):
            if not 0 < lead < N:
                raise ValueError("Step outside continuation")
            steps += 1
            now, capped = continuation.verify_step(line, steps, now, times[lead])
            caps += int(capped)
        if line.startswith("TWIN frame "):
            r = records[lead]
            frame = meta["row"]["origin"] + lead
            state = continuation.verify_frame(line, frame, times[lead], steps)
            if (
                now != times[lead]
                or (r["lead"], r["time_s"], r["frame"], r["limited"]) != (lead, now, frame, caps)
                or any(state[k] != r[k] for k in state)
                or not log.startswith((folder / branch / f"{lead:02}.log").read_bytes())
            ):
                raise ValueError("Clock, update or log mismatch")
            lead += 1
    if lead != N or steps <= 0:
        raise ValueError("Missing solver leads")
    return records


def error_rows(state, left, right, t, lead, metrics):
    values = np.array([metrics[k] for k in ("mse", "mean", "fluctuation")])
    if not np.isfinite(values).all() or values.shape != (3, 9) or (values < 0).any():
        raise ValueError("Unresolved error")
    np.testing.assert_allclose(values[1:].sum(axis=0), values[0], rtol=1e-12, atol=0)
    for name, row in zip((*FIELDS, "mean9"), [*values.T, values.mean(axis=1)], strict=True):
        yield (state, left, right, 2 * lead, 1e6 * (t[lead] - t[0]), name, *row)


def collect(references, folders):
    jobs = {load_json(p / "complete.json")["job"]: p for p in folders}
    if len(jobs) != len(folders) or jobs.keys() != {s + "-" + b for s in PANEL for b in PANEL[s]}:
        raise ValueError("Expected eight complete jobs")
    if digest(SCALE_FILE) != SCALE_PIN:
        raise ValueError("Changed scales")
    scales = load_json(SCALE_FILE)["moment9"]
    if tuple(scales["fields"]) != FIELDS:
        raise ValueError("Wrong field order")
    mean, std = (np.array(scales[k]) for k in ("mean", "std"))
    clocks, errors = [], []
    binaries = set()
    for state, branches in PANEL.items():
        ref = references / state
        meta, times, sha, archive = reference(ref, state)
        series = {"archive": archive}
        devices = set()
        for branch in branches:
            folder = jobs[state + "-" + branch]
            run, y = restart(folder, branch, meta, times, sha)
            series[branch] = y
            devices.add(run["device"])
            binaries.add(run["binary"])
            records = audit(folder, branch, meta, times)
            origin = continuation.check_initial(y[0], archive[0])
            np.testing.assert_allclose(origin, records[0]["relative_origin_rms"], rtol=1e-11, atol=0)
            for i, row in enumerate(records):
                actual = twins.metrics(y[i], archive[i], std)
                for key, v in actual.items():
                    np.testing.assert_allclose(v, row["archive"][key], rtol=1e-11, atol=0)
                clocks.append(
                    (
                        state,
                        branch,
                        2 * i,
                        1e6 * (times[i] - times[0]),
                        row["steps"],
                        row["rhs"],
                        row["stage2"],
                        row["stage3"],
                        row["limited"],
                        row["wall_s"],
                        max(origin[:8]) if not i else "",
                        origin[8] if not i else "",
                    )
                )
        if len(devices) != 4 or len(binaries) != 1:
            raise ValueError("Unmatched devices or binaries")
        # Direct differences in physical units preserve near-identical solver pairs.
        for left, right in combinations(series, 2):
            for i in range(N):
                values = twins.metrics(series[left][i], series[right][i], std)
                errors.extend(error_rows(state, left, right, times, i, values))
        verify_file(ref / "neural.npz", load_json(ref / "verified.json")["neural.npz"])
        truth = (archive - mean[:, None, None, None]) / std[:, None, None, None]
        with np.load(ref / "neural.npz", allow_pickle=False) as rec:
            if set(rec.files) != set(inputs.endpoints()):
                raise ValueError("Missing neural forecasts")
            for name in inputs.endpoints():
                z = rec[name]
                if z.shape != truth[1:].shape or z.dtype != np.float32:
                    raise ValueError("Mismatched forecast leads")
                for i, pred in enumerate(z, 1):
                    values = twins.metrics(pred, truth[i], np.ones(9))
                    errors.extend(error_rows(state, "archive", name, times, i, values))
    return clocks, errors


def export(references, folders, out):
    clocks, errors = collect(references, folders)
    for key, columns, rows in [
        (
            "clocks",
            "state branch nominal_us actual_us steps rhs stage2 stage3 caps solver_s max_origin_moment_rel_rms origin_phi_rel_rms",
            clocks,
        ),
        ("errors", "state left right nominal_us actual_us field mse mean_mse fluctuation_mse", errors),
    ]:
        with (out / f"restart-{key}.csv").open("w", newline="") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(columns.split())
            writer.writerows(rows)


def plot(out):
    import matplotlib.pyplot as plt

    with (out / "restart-errors.csv").open() as stream:
        data = {
            (r["state"], r["right"], int(r["nominal_us"])): r
            for r in csv.DictReader(stream)
            if r["left"] == "archive" and r["field"] == "mean9"
        }
    fig, grid = plt.subplots(2, 2, sharex=True, sharey=True, figsize=(11.5, 6.8))
    fig.subplots_adjust(left=0.09, right=0.974, bottom=0.12, top=0.785, wspace=0.11, hspace=0.16)
    fig.text(
        0.034,
        0.937,
        "Fluctuation errors separate the forecast from Gkeyll restarts",
        color="#162f47",
        weight="bold",
        fontsize=18,
    )
    leads = range(2, 33, 2)
    for i, state in enumerate(("low", "high")):
        for j, key in enumerate(("mean_mse", "fluctuation_mse")):
            ax = grid[i, j]
            for names, label, color, style in (
                (("d0", "d1"), "Unchanged restarts", "#097d84", "-"),
                (("plus", "minus"), "Perturbed restarts", "#6153ab", "--"),
                (("faft-zero-xl-1m",), "FAFT zero-shift XL 1M", "#c04c0b", "-"),
            ):
                values = [[float(data[state, n, t][key]) for t in leads] for n in names]
                ax.plot(leads, np.mean(values, axis=0), style, color=color, label=label, lw=2)
            ax.spines[:].set_visible(False)
            ax.grid(color="#dfe7ed", lw=0.7)
            ax.set(yscale="log", xticks=[2, 8, 16, 24, 32], xlim=(1.8, 32.2), ylim=(1e-10, 0.35))
            ax.set_yticks(10.0 ** np.arange(-9, 0, 2))
            ax.tick_params(length=0, colors="#435e70")
            if i == 0:
                ax.set_title(("Binormal mean", "Fluctuations")[j], loc="left", weight="bold", pad=9)
            if not j:
                ax.set_ylabel(
                    ("κ 1.2   δ −0.15", "κ 1.8   δ −0.60")[i] + "\nMSE vs archive", labelpad=9
                )
    fig.legend(
        *grid[0, 0].get_legend_handles_labels(),
        loc="upper left",
        bbox_to_anchor=(0.026, 0.919),
        ncols=3,
        frameon=False,
        handlelength=3,
    )
    fig.text(
        0.532,
        0.035,
        "Lead (µs)   ·   mean of nine standardized field errors   ·   log scale",
        ha="center",
    )
    fig.savefig(out / "restart-errors.png", dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--references", type=Path)
    cli.add_argument("--folders", type=Path, nargs=8)
    cli.add_argument("--out", type=Path, default=HERE)
    args = cli.parse_args()
    if args.references or args.folders:
        if not (args.references and args.folders):
            cli.error("Need both reference and branch folders")
        export(args.references, args.folders, args.out)
    plot(args.out)
