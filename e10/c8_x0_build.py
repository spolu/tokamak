"""E10-C8-X0: build exact, reversible overlays on the original MPI records. No evolution."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
from forecast import exports
from freerun import twins

from e0 import noise

from . import c8_x0 as x
from .c8 import require

ARMS = {"E+": ("elc", 1), "E-": ("elc", -1), "I+": ("ion", 1), "I-": ("ion", -1)}


def expected(p, kernels, choice):
    method = choice["method"]
    margin, _ = x.allowance(p, kernels)
    direction = x.directions(margin, method)
    cap = x.capacity(p, direction, method)
    target, limit = x.target(p.pressure, p.origin.response, p.origin.jac, cap, choice["mix"])
    require(limit >= choice["amplitude"], "Lost pressure capacity")
    change = target * choice["amplitude"]
    scale = np.divide(change, cap, out=np.zeros_like(cap), where=cap > 0)
    require((change[cap == 0] == 0).all() and (abs(scale) <= 1).all(), "Not feasible")
    return direction * scale[..., None, None], change


def replace(raw, mode, ids, values):
    """Keep every original header and coefficient not addressed by the overlay."""
    require(
        mode in x.METHODS.values()
        and ids.dtype == np.dtype("<u4")
        and values.dtype == np.dtype("<f8")
        and 0 < len(ids) == len(values)
        and np.all(ids[1:] > ids[:-1])
        and ids[-1] < np.prod(x.KINETIC[:-1])
        and np.isfinite(values).all(),
        "Invalid overlay",
    )
    # Global x,y,z,v,μ ordering, independent of MPI partition. Keep all original box bytes.
    changed = np.zeros(x.KINETIC[:-1], dtype=bool)
    edited = np.zeros(x.KINETIC[:-1])
    changed.ravel()[ids] = True
    edited.ravel()[ids] = values
    output = bytearray(raw)
    count = 0
    for _, lo, box in noise.blocks(output):
        region = tuple(slice(a, a + n) for a, n in zip(lo, box.shape[:-1], strict=True))
        inside = changed[region]
        count += int(inside.sum())
        box[..., mode][inside] = edited[region][inside]
    require(count == len(ids), "MPI coverage changed")
    return output


def apply(path, raw, expected, mode):
    """Apply a private overlay to a verified original, never to another altered state."""
    exports.verify_file(path, expected)
    with np.load(path, allow_pickle=False) as rec:
        require(
            str(rec["source"]) == hashlib.sha256(raw).hexdigest() and int(rec["mode"]) == mode,
            "Wrong base or coefficient",
        )
        result = replace(raw, mode, rec["indices"], rec["values"])
        require(
            hashlib.sha256(result).hexdigest() == str(rec["result"]) == expected["result"],
            "Overlay readback mismatch",
        )
    return result


def emit(folder, p, arm, mode, delta):
    sp, sign = ARMS[arm]
    require(p.sp == sp and np.isfinite(delta).all(), "Bad edit")
    original = p.f[..., mode]
    updated = original + sign * delta
    ids = np.flatnonzero(updated.ravel() != original.ravel()).astype("<u4")
    values = updated.ravel()[ids]
    require(len(ids) > 0, "Empty perturbation")
    digest = hashlib.sha256(replace(p.raw, mode, ids, values)).hexdigest()
    name = p.origin.side + "-" + arm + ".npz"
    source = hashlib.sha256(p.raw).hexdigest()
    x.b.src.atomic(
        folder,
        name,
        lambda f: np.savez_compressed(
            f, source=source, mode=mode, indices=ids, values=values, result=digest
        ),
    )
    path = folder / name
    entry = {
        "bytes": path.stat().st_size,
        "sha256": exports.digest(path),
        "result": digest,
        "source": source,
        "count": len(ids),
        "arm": arm,
        "side": p.origin.side,
    }
    restored = apply(path, p.raw, entry, mode)
    header, new = twins.decode(restored)
    require(header == p.header and np.array_equal(new[..., mode], updated), "Wrong emitted state")
    require(replace(restored, mode, ids, original.ravel()[ids]) == p.raw, "Unintended byte change")
    return name, entry


def run(root, folder, out):
    x.guard(root, folder, out)
    choice = x.read_choice(folder / "capacity")
    mode = x.METHODS[choice["method"]]
    kernels = x.Kernels(folder / "build/native.dylib")
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    manifest = {}
    for side in x.b.SIGNS:
        origin = x.Origin.load(root, folder, side)
        for sp in x.SPECIES:
            x.guard(root, folder, out)
            p = origin.species(folder, sp)
            delta, _ = expected(p, kernels, choice)
            for arm, (species, _) in ARMS.items():
                if sp != species:
                    continue
                x.guard(root, folder, out)
                name, entry = emit(out, p, arm, mode, delta)
                manifest[name] = entry
                print(name, entry["count"], entry["bytes"], flush=True)
            del p
    require(len(manifest) == 8, "Incomplete set")
    x.guard(root, folder, out)
    x.b.src.write_json(
        out,
        "overlays.json",
        {
            "choice": choice,
            "files": manifest,
            "revision": twins.REVISION,
            "origins": x.b.STATES,
            "frame": 505,
            "status": "constructed-not-evolved",
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "folder", "out"):
        parser.add_argument(name, type=Path)
    run(**vars(parser.parse_args()))
