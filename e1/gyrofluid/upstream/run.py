"""Run pinned upstream CPU executables. These decks are not Miller-scan replicas."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

FELTOR = "2aec34b39722ce6ae8c8b363981ae1ad4cb95589"
BOUT = "650bfc6d0b952dc567fca625b2721b7ee543a608"
MASS = 9.10938215e-31 / (2.01410177811 * 1.672621637e-27)
MODES = ("thermal", "isothermal", "feltor", "gem")


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def check_source(path, rev):
    if subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=path, text=True).strip() != rev:
        raise ValueError("Wrong upstream revision")
    subprocess.run(["git", "diff", "--quiet", "HEAD"], cwd=path, check=True)


def parameters(template, mode, end, dt, outputs, size, amplitude=0.1):
    """3D TCV equilibrium, isolated non-axisymmetric pulse. Time in ion cyclotron units."""
    if mode not in MODES[:-1] or size not in (1, 2, 4) or min(end, dt, outputs) <= 0:
        raise ValueError("Invalid FELTOR experiment")
    if not np.isclose(end / (outputs * dt), round(end / (outputs * dt)), atol=1e-10, rtol=0):
        raise ValueError("Choose an integral number of steps per sample")
    cfg = json.loads(template)
    cfg["grid"].update(n=2, Nx=12 * size, Ny=20 * size, Nz=8 * size)
    cfg["timestepper"].update(dt=dt, Tend=end, **{"output-mode": "Tend"})
    cfg["output"].update(inner_loop=1, itstp=1, maxout=outputs)
    cfg["elliptic"].update(eps_pol=[1e-8, 10, 10], eps_gamma=1e-8, eps_ampere=1e-8)
    cfg["magnetic_field"].update(curvmode="flutemode", file="tcv.json", scale=1.0)
    cfg["FCI"].update(refine=[2, 2])
    # Upstream's no-sheath path passes an empty vector to a DG operator.
    cfg["boundary"]["wall"].update(
        bc="fixed", nwall=1.0 if mode == "feltor" else [1.0, 1.0], twall=1.0, qwall=0.0
    )
    cfg["boundary"]["sheath"]["type"] = "insulating"
    cfg["boundary"]["bc"]["density"] = ["NEU", "NEU"]
    cfg["boundary"]["bc"]["aparallel"] = ["NEU", "NEU"]
    cfg["flags"] = []
    density = {
        "type": "profile",
        "profile": {"type": "const", "background": 1.0},
        "ntilde": {
            "type": "blob",
            "amplitude": amplitude,
            "posX": 0.72,
            "posY": 0.0,
            "sigma": 0.15,
            "parallel": "toroidal-gaussian",
            "sigma_z": 0.25,
            "revolutions": 1,
        },
        "damping": {"type": "none"},
        "invert": "none",
    }
    zero = {"type": "zero"}
    cfg["source"] = {**zero, "minne": 0.0}
    cfg["advection"]["type"] = "velocity-staggered"
    cfg["init"] = {
        "type": "fields",
        "density": {**density, "type": "ne"},
        "potential": {"type": "zero_pol"},
        "velocity": zero,
        "aparallel": zero,
    }
    if mode == "feltor":
        cfg["physical"].update(
            mu=-MASS,
            tau=1.0,
            beta=1e-4,
            resistivity=3.43e-6,
            viscosity="value",
            nu_parallel=[0.1, 0.1],
        )
        cfg["regularization"]["nu_parallel_n"] = 0.0
    else:
        cfg["physical"] = {"beta": 1e-4, "collisionality": 3.43e-6, "qlandau": 3.0}
        cfg["regularization"] = {
            "order": 2,
            "direction": "forward",
            "nu_perp": [1e-5] * 6,
            "nu_parallel": [0.0] * 6,
        }
        cfg["species"] = []
        for name, mu, z, k, pi in [("e", MASS, -1, 3.2, 0.73), ("i", 1.0, 1, 3.9, 0.96)]:
            init = {
                "type": "fields",
                "density": density,
                "pperp": density,
                "ppara": density,
                "velocity": zero,
                "qperp": zero,
                "qpara": zero,
            }
            source = {
                "density": zero,
                "pperp": zero,
                "ppara": zero,
                "minn": 0.0,
                "mint": 0.0,
                "minrate": 0.0,
                "minbeta": 0.25,
            }
            cfg["species"].append(
                {
                    "name": name,
                    "mu": mu,
                    "z": z,
                    "pi": pi,
                    "kappa": k,
                    "init": init,
                    "source": source,
                }
            )
        if mode == "isothermal":
            cfg["flags"].append("isothermal")
    return cfg


def inspect(nc, mode, expected):
    from netCDF4 import Dataset

    with Dataset(nc, "r") as f:
        tk = "t" if mode == "gem" else "time"
        t = np.asarray(f[tk][:], dtype=float)
        if t.ndim != 1 or len(t) < 2 or np.any(np.diff(t) <= 0) or not np.isfinite(t).all():
            raise ValueError("No valid time advancement")
        np.testing.assert_allclose([t[0], t[-1]], [0, expected], rtol=1e-6, atol=1e-11)
        stats = {}
        for key, v in f.variables.items():
            if v.ndim != 4 or v.dimensions[0] != tk:
                continue
            arr = v[:]
            if np.ma.getmaskarray(arr).any() or not np.isfinite(arr).all():
                raise ValueError("Missing/nonfinite " + key)
            arr = np.array(arr, dtype=float)
            end = arr[-1]
            stats[key] = {
                "change": float(np.sqrt(np.mean((end - arr[0]) ** 2))),
                "min": float(arr.min()),
                "max": float(arr.max()),
                "rms": float(np.sqrt(np.mean(end**2))),
                "nonzonal": float(np.sqrt(np.mean(end.var(axis=-1 if mode == "gem" else 0)))),
                "shape": list(arr.shape),
            }
        target = {"gem": "Ni", "feltor": "electrons"}.get(mode, "e-n")
        if target not in stats or not stats[target]["change"] > 0:
            raise ValueError(f"No density dynamics: {list(stats)}")
    return {"samples": t.tolist(), "fields": stats, "sha256": digest(nc)}


def run(root, dest, mode, end, dt, outputs, size, gem_dt, name, amplitude):
    folder = dest / name
    folder.mkdir(parents=True, exist_ok=False)
    if mode == "gem":
        tree = root / "bout"
        check_source(tree, BOUT)
        source = tree / "examples/gyro-gem"
        exe = tree / "build/examples/gyro-gem/gem-co"
        collocated = (source / "gem.cxx").read_bytes().replace(b"CELL_YLOW", b"CELL_CENTRE")
        if (exe.parent / "collocated.cxx").read_bytes() != collocated:
            raise ValueError("Unexpected change to the collocated GEM source")
        shutil.copyfile(source / "data/BOUT.inp", folder / "BOUT.inp")
        shutil.copyfile(source / "cyclone_68x32.nc", folder / "cyclone_68x32.nc")
        inputs = [
            "-d",
            ".",
            "mesh:staggergrids=false",
            f"solver:nout={outputs}",
            f"solver:timestep={gem_dt}",
            "solver:adaptive=false",
            "input:error_on_unused_options=false",
        ]
        nc = folder / "BOUT.dmp.0.nc"
        horizon = outputs * 1e-5
    else:
        tree = root / "feltor"
        check_source(tree, FELTOR)
        program = "feltor" if mode == "feltor" else "thermal"
        exe = tree / "build/cpu/src" / program / program
        src = tree / "src/feltor"
        js = parameters(
            (src / "input/tcv.json").read_bytes(), mode, end, dt, outputs, size, amplitude
        )
        (folder / "input.json").write_text(json.dumps(js, indent=2))
        shutil.copyfile(src / "geometry/tcv.json", folder / "tcv.json")
        inputs = ["input.json", "output.nc"]
        nc = folder / "output.nc"
        horizon = end
    evidence = {"mode": mode, "argv": inputs, "expected_end": horizon, "binary": digest(exe)}
    start = time.monotonic()
    try:
        with (folder / "stdout.log").open("xb") as log:
            r = subprocess.run(
                [str(exe.resolve()), *inputs],
                cwd=folder,
                check=False,
                stdout=log,
                stderr=subprocess.STDOUT,
                env=os.environ | {"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"},
                timeout=1800,
            )
        evidence.update(exit=r.returncode, elapsed=time.monotonic() - start)
        if r.returncode:
            raise RuntimeError(f"exit status {r.returncode}")
        evidence.update(inspect(nc, mode, horizon))
    except (
        OSError,
        KeyError,
        ValueError,
        RuntimeError,
        AssertionError,
        subprocess.TimeoutExpired,
    ) as exc:
        evidence["failure"] = str(exc)[:500]
    finally:
        (folder / "receipt.json").write_text(json.dumps(evidence, allow_nan=False, indent=2))
    print(name, evidence.get("failure", "verified"), round(time.monotonic() - start, 3), flush=True)
    return "failure" not in evidence


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("modes", nargs="+", choices=MODES)
    parser.add_argument("--end", type=float, default=1.0)
    parser.add_argument("--dt", type=float, default=0.05)
    parser.add_argument("--outputs", type=int, default=2)
    parser.add_argument("--gem-dt", type=float, default=1.00001e-6)
    parser.add_argument("--size", type=int, default=1)
    parser.add_argument("--amplitude", type=float, default=0.1, choices=(0.0, 0.1))
    args = parser.parse_args()
    with ProcessPoolExecutor(4) as pool:
        jobs = [
            pool.submit(
                run,
                args.root.resolve(),
                args.dest,
                mode,
                args.end,
                args.dt,
                args.outputs,
                args.size,
                args.gem_dt,
                mode,
                args.amplitude,
            )
            for mode in args.modes
        ]
        ok = [j.result() for j in jobs]
    raise SystemExit(0 if all(ok) else 1)
