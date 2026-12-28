"""E10-C8-X1: pin all branch inputs, verify native reconstruction and generate preflight references."""

import argparse
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from forecast import exports
from freerun import twins

from . import c8_boundary as b
from . import c8_x0 as x
from . import c8_x1 as one
from . import sep_trace as trace
from .c8 import require

OVERLAYS = "ad7b01b1155223dfa4836b9d9057f46f65435a6d0192a59ee5c5fdf57c54e737"
SOURCE = "b58c95e88161155d815a3de3e1538117fdb92b7b8b644cdabd8d505e35e659c8"
DRIVER = "38124220c2a588f6e44a369581923d46831703b0bb5092552468557e664859fc"


def projection(geo, side):
    winding = trace.deck_winding(1.8, b.phase.SHAPES[b.SIGNS[side]], geo["x"][:13], geo["z"])[
        :, -1
    ] / (2 * np.pi / 3)
    eye = np.broadcast_to(np.eye(96).reshape(96, 1, 24, 4), (96, 12, 24, 4))
    return trace.project(eye, winding).reshape(96, 12, 96).transpose(1, 0, 2)


def controls(root, side):
    evidence = b.pinned(root / "sepphase/verified.json", b.VERIFIED)
    _, clock, grid, geo, _ = b.materials(root, side)
    references = {
        "projection": projection(geo, side),
        "side": np.asarray(side),
        "step": np.array([grid.dx, grid.dy]),
        "factor": grid.factor,
        "times": clock[:2],
    }
    starts = {}
    for name in ("d0", "d1"):
        ref = evidence[side + "-" + name]
        data, _ = b.sep.load(Path(ref["folder"]), one.SID[side], name, clock, ref["pin"])
        starts[name] = data[:2].copy()
        references[name] = data[0, ..., 0] / x.SQ8
        residual = b.sep.face_check(data[:2, 8], geo, b.phase.SHAPES[one.SID[side]], name)
        computed = np.asarray([one.face(z[8], references) for z in data[:2]])
        np.testing.assert_allclose(computed, np.array(residual).T, atol=1e-12, rtol=1e-10)
    return references, starts


def prepare(root, folder):
    base = root / "inspect-c8/x0"
    x.guard(root, base, folder, exports.SPLIT.parent / "results/E10/c8/x1")
    out = folder / "refs"
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    manifest = b.pinned(base / "seeds/overlays.json", OVERLAYS)
    original = exports.SPLIT.parent / ".e0/noise/src/input.c"
    require(
        exports.digest(original) == SOURCE
        and manifest["revision"] == twins.REVISION
        and manifest["choice"] == {"method": "exchange", "mix": "capacity", "amplitude": 0.05},
        "Wrong experiment",
    )
    driver = one.driver(original.read_bytes())
    require(hashlib.sha256(driver.encode()).hexdigest() == DRIVER, "Unrecognized driver")
    x.b.src.atomic(out, "x1.c", lambda f: f.write(driver.encode()))
    cfg = {}
    for side, sid in one.SID.items():
        ref, originals = controls(root, side)
        origin = x.Origin.load(root, base, side)
        cfg[side] = {
            "sid": sid,
            "times": ref["times"].tolist(),
            "bases": origin.state["info"],
            "arms": {},
        }
        for sp in x.SPECIES:
            p = origin.species(base, sp)
            for label, (species, sign) in one.ARMS.items():
                if sp != species:
                    continue
                key = side + "-" + label
                file = side + "-" + label[0].upper() + ("+" if sign == 1 else "-") + ".npz"
                record = manifest["files"][file]
                require(record["source"] == origin.state["info"][sp]["sha256"], "Wrong base")
                with TemporaryDirectory(dir=folder) as tmp:
                    target = Path(tmp) / "checkpoint.gkyl"
                    one.apply(
                        base / "inputs" / side / (sp + ".gkyl"),
                        base / "seeds" / file,
                        target,
                        record,
                    )
                    header, f = twins.decode(target.read_bytes())
                    require(header == p.header, "Changed MPI header")
                    expected = origin.archive[:8].copy()
                    expected[x.SPECIES.index(sp) :: 2] = p.moment(f)
                    del f
                ref["expected_" + label] = expected[..., 0] / x.SQ8
                cfg[side]["arms"][label] = {**record, "file": file}
                # Dry run of the gate with native reference moments and unperturbed
                # potential. These are fixtures, not a Gkeyll initialization.
                for dg in originals.values():
                    test = dg[0].copy()
                    test[:8] = expected
                    src = np.ones((2, 3, 36, 24, 16, 8))
                    one.gate(key, test, src, ref, src)
                print(key, "input and fixtures verified", flush=True)
            del p
        x.b.src.atomic(out, side + ".npz", lambda f, data=ref: np.savez(f, **data))
    x.b.src.write_json(
        out,
        "plan.json",
        {
            "solver": twins.REVISION,
            "overlay": OVERLAYS,
            "driver": DRIVER,
            "arms": list(one.KEYS),
            "data": cfg,
            "references": {s: exports.digest(out / (s + ".npz")) for s in one.SID},
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "folder"):
        parser.add_argument(name, type=Path)
    prepare(**vars(parser.parse_args()))
