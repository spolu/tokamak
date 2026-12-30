"""Diagnose the first failed RK stage without using its state for another trajectory."""

import argparse
import csv
import re
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from . import benchmark as bench
from . import inputs, start


def export(root, job, out):
    inputs.guard(root, job, out, Path(__file__).parent)
    rows = []
    with TemporaryDirectory() as tmp:
        exe = Path(tmp) / "probe"
        subprocess.run(
            ["c++", "-O2", "-std=c++17", Path(__file__).with_suffix(".cpp"), "-o", exe], check=True
        )
        for sid in bench.PANEL:
            path = job / "fetched/out" / (sid + "-250-0.5")
            inputs.guard(path)
            ref = bench.native(root, sid)
            sample, t, _, failure = bench.fluid(path, sid, *ref[:2])
            match = re.fullmatch(
                r"STOP step=(\d+) t_us=\S+ species=(\d) xyz=(\d+),(\d+),(\d+) .*", failure
            )
            if not match:
                raise ValueError("Unexpected baseline stop")
            step, s, x, y, z = match.groups()
            pkt = Path(tmp) / "input.bin"
            pkt.write_bytes(start.pack(*start.case_input(root, sid)))
            result = subprocess.check_output(
                [exe, pkt, path / "failure.bin", s, x, y, z], text=True
            )
            (row,) = list(csv.DictReader(result.splitlines()))
            if row["first_stage"] != "1" or float(row["stage_Tpar"]) >= 0 or int(s) != 1:
                raise ValueError("First-stage mismatch")
            row = {k: float(v) for k, v in row.items()}
            np.testing.assert_allclose(
                row["electric"] + row["magnetic"] + row["acceleration"] - row["physical"],
                row["residual"],
                atol=1.0e-12,
            )
            np.testing.assert_allclose(
                row["face_rate"]
                - row["residual"] * row["Tperp"] / (row["Tperp"] + 0.5 * row["Tpar"]),
                row["shared_rate"],
                atol=1.0e-12,
            )
            rec = {
                "run": sid,
                "step": step,
                "start_us": int(step) * 0.008,
                "x": x,
                "y": y,
                "z": z,
                **row,
            }
            # Short startup comparison, not a 100-frame transport window.
            for tag, p, ny in (("Gkeyll", ref[2], ref[3]), ("fluid", sample, t["ny_rms"])):
                if len(ny) <= 80:
                    raise ValueError("Insufficient early support")
                sl = slice(41, 81)
                ring = p.fields[sl, 0, 11]
                rec[tag + "_ny"] = np.sqrt(np.mean(ny[sl] ** 2))
                rec[tag + "_sep_ne"] = (ring @ p.weight[11]).mean()
                rec[tag + "_sep_gamma_y"] = bench.instantaneous(p)[0][sl, 11].mean()
            rows.append(rec)
    with out.open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "job", "out"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    export(args.root, args.job, args.out)
