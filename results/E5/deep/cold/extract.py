"""Reduce authenticated Deep XXL diagnostics to paired time bins. No field loads or inference."""

import argparse
from pathlib import Path

import numpy as np
from forecast import exports
from freerun import startup_metrics as sm

from e0 import reference
from results.E3B.analyze import SITES, write
from results.E5.deep import endpoint
from results.E5.grid.curves import load

HERE = Path(__file__).resolve().parent
CHANNELS = ("ne", "Ti", "ne_rms", "exb_turb")


def bins(sid, truth, cold, invalid, switch):
    """Frame zero is input only. Right-closed 40 µs bins retain the final partial bin."""
    n = len(cold)
    if (
        truth.shape != (n + 1, 3, len(sm.TRACE))
        or cold.shape != truth[1:].shape
        or invalid.shape != (n, 6)
        or np.any(invalid < 0)
        or np.any(invalid > 36 * 24 * 16)
    ):
        raise ValueError("Unpaired startup series")
    site = list(SITES).index(12)
    for i in range(0, n, 20):
        j = min(i + 20, n)
        row = {"run": sid, "first": i + 1, "last": j, "switch_frame": switch}
        for name, a in (("gkeyll", truth[i + 1 : j + 1]), ("cold", cold[i:j])):
            for k in CHANNELS:
                x = a[:, site, sm.TRACE.index(k)]
                if np.isinf(x).any() or (k != "Ti" and not np.isfinite(x).all()):
                    raise ValueError("Nonfinite startup sample")
                # A missing temperature invalidates the whole bin, not its other diagnostics.
                row[f"{name}_{k}"] = x.mean()
        for key, count in zip(reference.POSITIVE, invalid[i:j].sum(0), strict=True):
            row[f"invalid_{key}"] = int(count)
        yield row


def export(root, dest):
    evidence = root / "post/evidence"
    ledger = root / "w01/result.json"
    if exports.digest(ledger) != load(root / "w01/results.json")["panel"]:
        raise ValueError("Changed ledger")
    endpoint.verify(evidence, ledger)
    model = evidence / endpoint.DEEP
    ident = load(model / "identity.json")
    end = load(model / "selection.json")["terminal"]
    if end["step"] != 400000 or ident["split"] != exports.PIN:
        raise ValueError("Wrong checkpoint or split")
    rows = []
    markers = ident["settings"]["validation_markers"]
    for case, marker in zip(exports.cohort("validation"), markers, strict=True):
        sid = case.sid
        report = load(model / f"physics/{sid}.json")
        info = report["cold"]
        with np.load(model / f"metrics/{sid}.npz", allow_pickle=False) as z:
            frames = z["frame"]
            n = len(frames) - 1
            if (
                report["checkpoint_sha256"] != end["checkpoint_sha256"]
                or str(z["sid"]) != sid
                or report["sid"] != sid
                or str(z["marker"]) != marker
                or tuple(z["channels"]) != sm.TRACE
                or info["failure"]
                or (info["first"], info["last"], info["steps"]) != (1, n, n)
                or len(z["cold_trace"]) != n
            ):
                raise ValueError("Incomplete cold run or changed identity")
            np.testing.assert_array_equal(frames, np.arange(n + 1))
            np.testing.assert_allclose(z["time_s"] * 1e6, frames * 2, atol=0.05, rtol=0)
            rev = z["revision"]
            (switch,) = np.flatnonzero(rev[1:] != rev[:-1]) + 1
            counts = z["cold_grid"]
            for label, start in (("age", 400), ("tail", n - 99)):
                w = report["windows"][label]
                if w["failure"] or w["steps"] != 100 or w["start"] != start:
                    raise ValueError("Unmatched endpoint window")
                observed = np.asarray(w["validity"]["by_lead_and_x"]).sum(2)
                np.testing.assert_array_equal(observed, counts[start - 1 : start + 99])
            rows.extend(bins(sid, z["truth_trace"], z["cold_trace"], counts, switch))
    dest.mkdir(exist_ok=True, parents=True)
    write(dest / "traces.csv", rows)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source", type=Path, required=True)
    cli.add_argument("--dest", type=Path, default=HERE)
    args = cli.parse_args()
    export(args.source, args.dest)
