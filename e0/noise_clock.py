"""Read-only E0 restart clock and electrostatic mode diagnostics. Never launch the solver."""

import argparse
import hashlib
import json
import re
import tarfile
from itertools import combinations
from pathlib import Path

import numpy as np

from e0 import omega
from e0.manifest import PIN, digest
from e0.moment9 import FIELDS, Moment9
from e0.native import decode
from e0.noise import ORIGINS, RUN, STEM, check_frame
from e0.noise_loss import loss
from e0.noise_score import check_receipt, read_pair
from e0.physics import EV, average
from e0.review import check, read


# Driver in noise_run.py prints step 1 and every 25th accepted step, not every attempt.
def clock(text, steps, origin, times):
    start, end = times
    samples = []
    for line in text.splitlines():
        if line.startswith("E0 step "):
            _, _, index, t, dt = line.split()
            check(t.startswith("t=") and dt.startswith("dt="), "Malformed sample")
            samples.append((int(index), float(t[2:]), float(dt[3:])))
    check([s[0] for s in samples] == [1, *range(25, steps + 1, 25)], "Wrong accepted step support")
    t, dt = np.asarray(samples)[:, 1:].T
    check(
        np.all(np.diff(t) > 0)
        and np.all((dt > 0) & (dt <= t - start + 1e-18))
        and t[-1] <= end
        and start + dt[0] == t[0],
        "Invalid clock",
    )
    [(target, count, actual)] = re.findall(r"^E0 reached target (\d+) (\d+) (\S+)$", text, re.MULTILINE)
    check((int(target), int(count), float(actual)) == (origin + 1, steps, end), "Wrong endpoint")

    def counter(name):
        [value] = re.findall(r"^Number of " + re.escape(name) + r" (\d+)$", text, re.MULTILINE)
        return int(value)

    check(counter("update calls") == steps, "Update count")
    fe = counter("forward-Euler calls")
    # Both pinned versions also increment nstage_2_fail on each stage-3 retry.
    retries = counter("RK stage-2 failures")
    third = counter("RK stage-3 failures")
    check(retries >= third and fe == 3 * steps + 2 * retries + third, "RK retry accounting")
    return {
        "steps": steps,
        "fe_calls": fe,
        "retries_stage2_only": retries - third,
        "retries_stage3": third,
        "mean_dt_ns": 1e9 * (end - start) / steps,
        "samples": samples,
    }


def compare_clocks(a, b):
    count = min(len(a["samples"]), len(b["samples"]))
    x, y = (np.array(r["samples"][:count]) for r in (a, b))
    check(np.array_equal(x[:, 0], y[:, 0]), "Mismatched step indices")
    lag, diff = (1e9 * (x[:, 1:] - y[:, 1:])).T
    return {
        "count_difference": abs(a["steps"] - b["steps"]),
        "samples": count,
        "identical_dt": int(np.count_nonzero(diff == 0)),
        "dt_rms_ns": float(np.sqrt(np.mean(diff**2))),
        "dt_max_ns": float(np.max(abs(diff))),
        "clock_max_ns": float(np.max(abs(lag))),
        "clock_rms_ns": float(np.sqrt(np.mean(lag**2))),
    }


def y_zero(x):
    """Integrate over y; keep the orthogonal (1,x,z,xz) P1 modes, scaled to cell RMS."""
    return x.mean(axis=1)[..., [0, 1, 3, 5]] / np.sqrt(8)


def shape_probe(phi, current, density, geo):
    """Cold-electron Rayleigh scale of an observed ky=0 potential difference, NOT an eigenvalue."""
    dx, dz = (np.diff(geo[k])[0] for k in ("x", "z"))
    radial, inertia, coeff = omega.weights(geo, density)
    p = y_zero(phi)
    # Orthogonal P1 slopes: 2 sqrt(3)/dx converts a unit-RMS linear basis function.
    gx = p[..., [1, 3]] * (2 * np.sqrt(3) / dx)
    gz = p[..., [2, 3]] * (2 * np.sqrt(3) / dz)
    parallel = np.sum(inertia * np.sum(gz**2, axis=-1))
    perpendicular = np.sum(radial * np.sum(gx**2, axis=-1))
    check(parallel > 0 and perpendicular > 0, "Degenerate gradient")
    frequency = np.sqrt(parallel / perpendicular)
    force = coeff * gz[..., 0]
    j = y_zero(current)[..., 0]
    check(np.linalg.norm(j) > 0 and np.linalg.norm(force) > 0, "Degenerate current or force")
    return {
        "omega_rad_s": float(frequency),
        "rk3_imaginary_axis_dt_ns": float(np.sqrt(3) * 1e9 / frequency),
        "current_gradient_cosine": float(np.sum(force * j) / np.linalg.norm(force) / np.linalg.norm(j)),
        "z_slope_share": float(np.sum(p[..., 2:] ** 2) / np.sum(p**2)),
        "phi_zero_share": zero_share(phi),
        "current_zero_share": zero_share(current),
    }


def zero_share(dg):
    v = dg[..., 0]
    return float(np.mean(v.mean(axis=1) ** 2) / np.mean(v**2))


def branch(folder, case):
    origin, tag = case["origin"], case["branch"]
    name = f"{origin}-{tag}"
    proof = read(folder / "verified.json")
    path = folder / "outputs.tar"
    check(proof == {"count": 22, "sha256": digest(path), "case": name}, "Changed mirror")
    with tarfile.open(path, "r:") as tar:
        members = tar.getmembers()
        check(len(members) == len({f.name for f in members}) == 25, "Output inventory")
        check(
            all(m.isfile() and m.name == Path(m.name).name and m.size < 1_000_000 for m in members),
            "Unsafe output",
        )
        receipt = json.loads(tar.extractfile("reached.json").read())
        check_receipt(receipt, case)
        info = clock(
            tar.extractfile("solver.log").read().decode(), receipt["steps"], origin, case["times_s"]
        )
        result = {}
        for field in FIELDS:
            key = "field" if field == "phi" else field
            member = f"{STEM}-{key}_{origin + 1}.gkyl"
            raw = tar.extractfile(member).read()
            check(hashlib.sha256(raw).hexdigest() == receipt["files"][member], "Changed output")
            h, _, result[field] = decode(raw)
            check_frame(h, origin + 1, case["times_s"][1], ORIGINS[origin], False)
    return result, info, receipt["binary"]


def frame(data):
    return np.stack([average(data[k])[0] for k in FIELDS]).astype("<f4")


def inspect(root, geo, std, view=None):
    plan = read(root / "inputs/plan.json")
    check(
        plan["manifest"] == PIN and plan["id"] == RUN and plan["controls"] == [1.7, -0.6, 0.5],
        "Wrong experiment",
    )
    output = {}
    for origin in ORIGINS:
        states, clocks, binaries = {}, {}, set()
        cases = [c for c in plan["cases"] if c["origin"] == origin]
        check(len(cases) == 3 and {c["branch"] for c in cases} == set("ABC"), "Incomplete triple")
        times = cases[0]["times_s"]
        for case in cases:
            label = case["branch"]
            check(
                case["times_s"] == times and case["revision"] == ORIGINS[origin],
                "Clock or version mismatch",
            )
            states[label], clocks[label], binary = branch(root / f"rtx/results/{origin}-{label}", case)
            binaries.add(binary)
        check(len(binaries) == 1, "Changed binary")
        _, archived = read_pair(root / "stage/native", plan["sha256"], origin, times, FIELDS)
        states["archive"] = {key: pair[1] for key, pair in archived.items()}
        states["start"] = {key: pair[0] for key, pair in archived.items()}
        density = y_zero(states["start"]["elc_M0"])[..., 0]
        freqs, shapes, force = omega.modes(geo, density)
        pinned_freqs, pinned, _ = omega.modes(geo, density, pin_sol=True)
        radial = omega.weights(geo, density)[0]
        pairs = {}
        for x, y in [*combinations("ABC", 2), ("A", "archive"), ("start", "archive")]:
            a, b = states[x], states[y]
            comparison = loss(frame(a), frame(b), std)
            phi = a["phi"] - b["phi"]
            current = EV * ((a["ion_M1"] - b["ion_M1"]) - (a["elc_M1"] - b["elc_M1"]))
            item = shape_probe(phi, current, density, geo)
            item["overlap"] = omega.radial_overlap(y_zero(phi), shapes, radial)
            item["pinned_overlap"] = omega.radial_overlap(y_zero(phi), pinned, radial)
            item.update(
                mse=comparison["loss"], mean_y_fraction=comparison["mean_y_loss"] / comparison["loss"]
            )
            if y in clocks:
                item.update(compare_clocks(clocks[x], clocks[y]))
            pairs[f"{x}/{y}"] = item
        output[str(origin)] = {
            "clocks": clocks,
            "pairs": pairs,
            "proxy_rad_s": freqs.tolist(),
            "pinned_proxy_rad_s": pinned_freqs.tolist(),
        }
        if view is not None:
            actual = view[origin : origin + 2]
            for k, label in enumerate(("start", "archive")):
                check(np.array_equal(actual[k], frame(states[label])), "Export or clock changed")
            if origin == 550:
                output[str(origin)]["other_increments"] = omega.archive_power(view, shapes, force)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Private mirrors, plan and native comparisons")
    parser.add_argument("geometry", type=Path, help="Verified core/geometry.npz for 00193")
    parser.add_argument("marker", type=Path, help="Verified _verified.json for 00193")
    parser.add_argument("--arrays", type=Path, help="Optional 00193 core.npy and extended.npy")
    parser.add_argument("--indices", type=Path, help="Matching <bundle>-index.json files")
    args = parser.parse_args()
    marker = read(args.marker)
    check(
        marker["id"] == RUN
        and marker["source_manifest"] == PIN
        and marker["role"] == "fit"
        and marker["objects"]["core/geometry.npz"]["sha256"] == digest(args.geometry),
        "Wrong geometry",
    )
    scales = read(Path("results/E0/train32-scales.json"))["moment9"]
    check(tuple(scales["fields"]) == FIELDS, "Wrong field order")
    check(bool(args.arrays) == bool(args.indices), "Supply both arrays and indices")
    view = None
    if args.arrays:
        arrays, indices = [], []
        for k in ("core", "extended"):
            path, index = args.arrays / f"{k}.npy", args.indices / f"{k}-index.json"
            for p, name in [(path, "fields.npy"), (index, "index.json")]:
                check(digest(p) == marker["objects"][f"{k}/{name}"]["sha256"], "File changed")
            arrays.append(np.load(path, mmap_mode="r", allow_pickle=False))
            indices.append(read(index))
        check(indices[0]["frame"] == list(range(645)), "Unexpected 00193 frame sequence")
        view = Moment9(*arrays, *indices)
    with np.load(args.geometry, allow_pickle=False) as g:
        out = inspect(args.root, dict(g), np.array(scales["std"]), view)
    print(json.dumps(out, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
