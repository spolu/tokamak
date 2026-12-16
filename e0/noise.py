"""E0-noise-floor: prepare three paired, one-frame restarts of train8 run 00193.

Read native float64 MPI checkpoints; write single-mode replacements and a private
run plan, not a training export. No downloads, cloud operations or solver starts.
"""

import argparse
import hashlib
import json
import math
import struct
from functools import partial
from pathlib import Path

import numpy as np

from e0.catalog import REVISIONS, SPECIES, STEP
from e0.manifest import PIN, admission, digest
from e0.moment9 import FIELDS
from e0.native import decode, header, validate
from e0.physics import MASS, moments

RUN = "00193"
STEM = "gkeyll_tcv_miller_scan_" + RUN
ORIGINS = {25: REVISIONS[0], 125: REVISIONS[0], 550: REVISIONS[1]}
GRID = (36, 24, 16, 12, 8)
# Zero-based gkhybrid modes: 4 = v_parallel, 15 = v_parallel * mu.
CHANGES = {"B": (4, 1e-10), "C": (15, 1e-3)}


def blocks(raw):
    """Byte offsets and views of the original MPI boxes, in file order."""
    h = header(raw)
    validate(raw, h)
    if (
        h.kind != 3
        or h.components != 48
        or h.dtype != "<f8"
        or len(h.cells) != 5
        or h.meta.get("basisType") != "gkhybrid"
        or h.meta.get("polyOrder") != 1
    ):
        raise ValueError("Not a native 3x2v hybrid P1 MPI restart")
    (count,) = struct.unpack_from("<Q", raw, h.offset)
    pos = h.offset + 8
    for _ in range(count):
        box = struct.unpack_from("<11Q", raw, pos)
        pos += 88
        lo = tuple(i - 1 for i in box[:5])
        sizes = tuple(i - j for i, j in zip(box[5:10], lo, strict=True))
        x = np.frombuffer(raw, "<f8", box[-1] * 48, pos).reshape(*sizes, 48)
        yield pos, lo, x
        pos += x.nbytes


def perturb(raw, branch):
    """Change exactly one velocity mode. Never touch the spatial boundary layers."""
    mode, epsilon = CHANGES[branch]
    nx, ny, nz, _, _ = header(raw).cells
    output = bytearray(raw)
    parts = []
    norm2 = delta2 = 0.0
    for pos, lo, f in blocks(output):
        if not np.isfinite(f).all():
            raise ValueError("Nonfinite distribution")
        i, j, k = (np.arange(size) + a for a, size in zip(lo[:3], f.shape[:3], strict=True))
        # Smooth, periodic binormal modulation, independent of domain decomposition.
        inside = ((i > 0) & (i < nx - 1))[:, None, None] & ((k > 0) & (k < nz - 1))[None, None, :]
        wave = inside * np.cos(2 * np.pi * (j[None, :, None] + 0.5) / ny)
        norm2 += np.einsum("i,i->", f.ravel(), f.ravel())
        original = f[..., mode].copy()
        selected = f[..., mode]
        np.add(
            original,
            epsilon * wave[..., None, None] * f[..., 0],
            out=selected,
            where=inside[..., None, None],
        )
        delta2 += np.sum((selected - original) ** 2)
        parts.append((pos, selected.tobytes()))
    if not (math.isfinite(norm2) and 0 < delta2 <= (1.001 * epsilon) ** 2 * norm2):
        raise ValueError("Invalid perturbation size")
    return output, parts, math.sqrt(delta2 / norm2)


def check_frame(h, frame, clock, revision, kinetic):
    expected = (GRID, "gkhybrid", 48) if kinetic else (GRID[:3], "serendipity", 8)
    if (
        (h.cells, h.meta.get("basisType"), h.components) != expected
        or h.dtype != "<f8"
        or h.meta.get("polyOrder") != 1
        or h.meta.get("frame") != frame
        or h.meta.get("Git_commit_hash") != revision
        or h.meta.get("time") != clock
        or not math.isfinite(clock)
        or abs(clock - frame * STEP) > 100e-9
    ):
        raise ValueError(f"Wrong checkpoint layout, revision or clock at {frame}")


def check_change(before, after, branch, reintegrate):
    mode = CHANGES[branch][0]
    if not np.any(before[..., mode] != after[..., mode]):
        raise ValueError("Ineffective perturbation")
    for part in (slice(None, mode), slice(mode + 1, None)):
        if not np.array_equal(before[..., part], after[..., part]):
            raise ValueError("Unintended mode change")
    left, right = reintegrate(before), reintegrate(after)
    changed = {
        key for key in ("M0", "M1", "M2par", "M2perp") if not np.array_equal(left[key], right[key])
    }
    if (branch == "C" and changed) or (
        branch == "B" and ("M1" not in changed or changed - {"M1", "M2par"})
    ):
        raise ValueError("Unexpected moment support")
    return sorted(changed)


def prepare(source, dest):
    row = admission(RUN)
    dest.mkdir(mode=0o700, parents=True, exist_ok=False)
    report = {"id": RUN, "manifest": PIN, "cases": [], "sha256": {}}

    def read(key):
        path = source / f"{STEM}-{key}.gkyl"
        if path.is_symlink() or not path.is_file() or not 1 <= path.stat().st_size <= 510_000_000:
            raise ValueError("Invalid source file")
        data = path.read_bytes()
        report["sha256"][path.name] = hashlib.sha256(data).hexdigest()
        return data

    bmag = decode(read("bmag_corn"))[2]
    # Compare pre-geometry velocity contractions, not absolute physical densities.
    # Both branches share the same spatial Jacobian, missing from this partial tar.
    identity = np.zeros_like(bmag)
    identity[..., 0] = np.sqrt(8)
    maps = {s: decode(read(s + "_mapc2p_vel")) for s in SPECIES}
    for origin, rev in ORIGINS.items():
        clocks = []
        for frame in (origin, origin + 1):
            for field in ("field", *FIELDS[:-1]):
                h, _, _ = decode(read(f"{field}_{frame}"))
                if field == "field":
                    clocks.append(h.meta["time"])
                check_frame(h, frame, clocks[-1], rev, False)
        plans = {a: {} for a in ("A", *CHANGES)}
        for species in SPECIES:
            name = f"{species}_{origin}"
            raw = read(name)
            h, _, before = decode(raw)
            check_frame(h, origin, clocks[0], rev, True)
            vm, grid, vmap = maps[species]
            if (vm.lower, vm.upper) != (h.lower[3:], h.upper[3:]):
                raise ValueError("Velocity map mismatch")
            dv = tuple(axis[1] - axis[0] for axis in grid)

            integrate = partial(moments, vmap=vmap, dv=dv, bmag=bmag, jac=identity, mass=MASS[species])

            plans["A"][species] = {"sha256": hashlib.sha256(raw).hexdigest()}
            for label, (mode, epsilon) in CHANGES.items():
                output, parts, relative = perturb(raw, label)
                hh, _, after = decode(output)
                if hh != h:
                    raise ValueError("Changed checkpoint header")
                changed = check_change(before, after, label, integrate)
                patch = dest / f"{name}.{label}.bin"
                with patch.open("xb") as stream:
                    for _, data in parts:
                        stream.write(data)
                plans[label][species] = {
                    "sha256": hashlib.sha256(output).hexdigest(),
                    "patch": patch.name,
                    "patch_sha256": digest(patch),
                    "blocks": [(pos, len(data) // 8) for pos, data in parts],
                    "mode": mode,
                    "epsilon": epsilon,
                    "relative_dg_l2": relative,
                    "changed_contractions": changed,
                }
                del output, after
            del raw, before
        for label, sources in plans.items():
            report["cases"].append(
                {
                    "origin": origin,
                    "revision": rev,
                    "branch": label,
                    "times_s": clocks,
                    "sources": sources,
                }
            )
    report["controls"] = [row[k] for k in ("kappa", "delta", "power_MW")]
    with (dest / "plan.json").open("x") as out:
        json.dump(report, out, sort_keys=True, indent=2, allow_nan=False)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("native", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    print(len(prepare(args.native, args.dest)["cases"]), "prepared; not run")
