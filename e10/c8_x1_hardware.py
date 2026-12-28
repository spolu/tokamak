"""Independent comparison of pre-existing E3 H100 and L40S zero-step controls."""

import argparse
import json
from pathlib import Path

import numpy as np
from forecast.exports import digest

from . import c8_boundary as b
from . import c8_x1 as x
from . import c8_x1_prepare as prep

MANIFEST = "e8ed05f1c2a15642c052f0072973c8371b34ee9a5dbcb166c56432fcecd1b5da"
STATE = "2fa1f2ada22aaf805d56586ca3672522ca90ed64ebe1d50a49d03d697efacfe7"


def compare(root):
    source = root / "paired-restarts"
    recovery = source / "recovery"
    b.guard(root, source, recovery, recovery / "high", source / "readback/high")
    state = b.pinned(source / "readback/high/state.json", STATE)
    entries = b.pinned(recovery / "preserved.json", MANIFEST)
    refs, _ = prep.controls(root, "nt")
    x.need(
        state["solver"] == x.twins.REVISION
        and state["sid"] == x.SID["nt"]
        and len(state["devices"]) == 4
        and all("H100" in gpu for gpu in state["devices"]),
        "Wrong reference hardware",
    )
    rows = []
    for arm in ("d0", "d1"):
        key = f"high/{arm}.npz"
        path = recovery / key
        meta = entries[key]
        x.need(
            digest(path) == meta["sha256"] and path.stat().st_size == meta["bytes"], "Changed start"
        )
        with np.load(path, allow_pickle=False) as rec:
            dg = rec["dg"]
            info = json.loads(str(rec["info"]))
            x.need(
                str(rec["sid"]) == state["sid"]
                and str(rec["branch"]) == arm
                and info["steps"] == info["rhs"] == info["lead"] == 0
                and info["frame"] == 505
                and info["time_s"] == refs["times"][0]
                and dg.shape == (9, 36, 24, 16, 8)
                and np.isfinite(dg).all(),
                "Not a native zero-step start",
            )
        face, other = x.face(dg[8], refs)
        h = dg[..., 0] / np.sqrt(8)
        v = x.drift(h[8], refs)
        for label in ("d0", "d1"):
            a = refs[label]
            u = x.drift(a[8], refs)
            rows.append(
                {
                    "H100": arm,
                    "L40S": label,
                    "moments": max(x.relative(h[j], a[j]) for j in range(8)),
                    "phi": x.relative(h[8], a[8]),
                    "vx": x.relative(v[0], u[0]),
                    "vy": x.relative(v[1], u[1]),
                    "mean_y_rms_m_s": float(np.sqrt(np.mean((v[1] - u[1]).mean(1) ** 2))),
                    "original_face": face,
                    "alternative_face": other,
                }
            )
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    b.guard(args.root, args.out)
    args.out.mkdir(exist_ok=False, mode=0o700)
    b.dump(args.out, "starts", compare(args.root))
