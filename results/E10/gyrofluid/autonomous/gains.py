"""Compare native gains over the same numbered frames, not ratios between solvers."""

import csv
import math
from pathlib import Path


def compare(trace, onset):
    """Fixed archived k; all consecutive regular-frame pairs, no amplitude fit."""
    for sid, k in (("00194", 11), ("00222", 7)):
        series = {}
        for arm in ("base", "seam"):
            (check,) = [r for r in onset if (r["run"], r["arm"]) == (sid, arm)]
            if check["complete"] != "1" or check["joint_gate"] != "1" or int(check["expected_k"]) != k:
                raise ValueError("Both original checks and the matched pair are required")
            frames = [
                r
                for r in trace
                if (r["run"], r["arm"], r["field"]) == (sid, arm, "ne") and 1 <= int(r["tag"]) <= 8
            ]
            if [int(r["tag"]) for r in frames] != list(range(1, 9)):
                raise ValueError("Bad native sequence")
            series[arm] = frames

        for j in range(1, 8):
            row = {"run": sid, "k": k, "from_frame": j, "to_frame": j + 1}
            for arm, frames in series.items():
                a, b = frames[j - 1 : j + 1]
                lo, hi = (math.sqrt(float(t[f"power_k{k}"])) for t in (a, b))
                if not (math.isfinite(lo) and math.isfinite(hi) and lo > 0 and hi > 0):
                    raise ValueError("Undefined mode gain")
                row[arm + "_from_us"] = a["us"]
                row[arm + "_to_us"] = b["us"]
                row[arm + "_from_rms"] = lo
                row[arm + "_to_rms"] = hi
                row[arm + "_gain"] = hi / lo
            row["base_over_seam_at_end"] = row["base_to_rms"] / row["seam_to_rms"]
            yield row


if __name__ == "__main__":
    root = Path(__file__).parent / "startup"
    with (root / "trace.csv").open() as f, (root / "onset.csv").open() as g:
        rows = list(compare(list(csv.DictReader(f)), list(csv.DictReader(g))))
    with (root / "gains.csv").open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
