"""Near-matched Gkeyll G0→G1 references only. No off-power solver target for later inputs."""

import argparse
import csv
from pathlib import Path

import numpy as np
from forecast import exports
from forecast.stats import Transform
from freerun import inputs
from freerun import startup_metrics as sm

from results.E5.deep.power.probe import CASES, DEEP, POWERS, identity, load, measure


def export(root, receipts, pairs, dest):
    ident, _ = identity(root, DEEP)
    files = load(root / "w01/result.json")["artifacts"]
    f = Transform(**{k: np.array(v) for k, v in ident["transforms"]["fields"].items()})
    rows = []
    for case in CASES:
        group = [
            c for c in exports.cohort("validation") if (case.kappa, case.delta) == (c.kappa, c.delta)
        ]
        if tuple(c.power for c in group) != POWERS:
            raise ValueError("Wrong power grouping")
        with np.load(pairs / f"{case.sid}.npz", allow_pickle=False) as one:
            base, control = one["fields"].astype(float)
        with np.load(receipts / case.prefix / "core/geometry.npz", allow_pickle=False) as g:
            geo = dict(g)
        for c in group:
            marker, static, _, _, _ = inputs.inspect(receipts, c)
            if marker != ident["settings"]["validation_markers"][exports.cohort("validation").index(c)]:
                raise ValueError("Unverified validation case")
            with np.load(pairs / f"{c.sid}.npz", allow_pickle=False) as z:
                x = z["fields"]
                dt = float(z["dt"])
                if (
                    str(z["marker"]) != marker
                    or str(z["run"]) != c.sid
                    or x.shape != (2, 9, 36, 24, 16)
                    or x.dtype != np.dtype("<f4")
                    or not np.isfinite(x).all()
                ):
                    raise ValueError("Invalid prefix")
            with np.load(receipts / c.prefix / "core/geometry.npz", allow_pickle=False) as g:
                for key in ("x", "y", "z", "jacobgeo", "bmag", "b_i", "gij"):
                    np.testing.assert_array_equal(geo[key], g[key])
            np.testing.assert_array_equal(static[0], geo["jacobgeo"])
            key = f"{DEEP}/metrics/{c.sid}.npz"
            path = root / "post/evidence" / key
            exports.verify_file(path, files[key])
            with np.load(path, allow_pickle=False) as z:
                if dt != z["time_s"][1] or str(z["marker"]) != marker:
                    raise ValueError("Changed clock or export")
                np.testing.assert_array_equal(sm.initial(x[0], geo)["initial"], z["initial"])
                np.testing.assert_allclose(sm.trace(x, geo), z["truth_trace"][:2], rtol=1e-8, atol=1e-6)
            np.testing.assert_array_equal(f.apply(x[0], 0), f.apply(base, 0))
            np.testing.assert_array_equal(x[0, [0, 1, 4, 5, 6, 7]], base[[0, 1, 4, 5, 6, 7]])
            start_delta = np.max(abs(x[0] - base) / f.std[:, None, None, None])
            rows.append(
                {
                    "run": case.sid,
                    "reference": c.sid,
                    "kappa": c.kappa,
                    "delta": c.delta,
                    "power_MW": c.power,
                    "dt_us": dt * 1e6,
                    "G0_max_std_diff": start_delta,
                    **measure(x[1], x[0], geo, f.std),
                    "rms_vs_1MW": np.sqrt(
                        np.mean(((x[1] - control) / f.std[:, None, None, None]) ** 2)
                    ),
                }
            )
    dest.mkdir(exist_ok=True, parents=True)
    with (dest / "gkeyll.csv").open("x", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "receipts", "pairs", "dest"):
        cli.add_argument("--" + name, type=Path, required=True)
    args = cli.parse_args()
    export(**vars(args))
