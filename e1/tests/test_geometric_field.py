"""Check geometric Q1 projection against real-space finite-element assembly."""

import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from gyrofluid import inputs, start
from gyrofluid.geometric.reference import HATS, NX, NZ, real_corners


@pytest.fixture(scope="module", params=[24, 48])
def binaries(request, tmp_path_factory):
    if not shutil.which("c++"):
        pytest.skip("C++17 required")
    ny = request.param
    folder = tmp_path_factory.mktemp(f"field-{ny}")
    root = Path(start.__file__).parent
    flags = ["-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror", "-DGF_TEST", f"-DGF_DRIVE_Y={ny}"]
    for source in (root / "geometric/check_field.cpp", root / "spatial/check_poisson.cpp"):
        inputs.guard(source.parent, folder)
        subprocess.run(["c++", *flags, source, "-o", folder / source.stem], check=True)
    return ny, folder / "check_field", folder / "check_poisson"


def run_field(exe, folder, base, nodal, metric, charge):
    inputs.guard(exe.parent, folder)
    paths = [folder / f"{name}.bin" for name in ("base", "nodal", "metric", "charge", "phi")]
    for path, data in zip(paths[:-1], (base, nodal, metric, charge), strict=True):
        data.tofile(path)
    subprocess.run([exe, *paths], check=True, capture_output=True)
    return np.fromfile(paths[-1]).reshape(charge.shape)


def geometry():
    base = np.zeros((NX, NZ, 20))
    base[..., 0] = 1.5
    base[..., 14:17] = (1.1, -0.3, 1.6)
    nodal = np.repeat(base[:, :, None], 8, axis=2)
    metric = np.broadcast_to(base[0, 0, 14:17], (NX, NZ + 1, 3)).copy()
    return base, nodal, metric


def test_geometric_field(binaries, tmp_path):
    ny, exe, legacy = binaries
    rng = np.random.default_rng(413)
    charge = rng.normal(size=(NX, NZ, ny, 8))
    base, nodal, metric = geometry()
    constant = run_field(exe, tmp_path, base, nodal, metric, charge)
    old = subprocess.check_output([legacy], input=base.tobytes() + charge.tobytes())
    np.testing.assert_array_equal(constant, np.frombuffer(old).reshape(charge.shape))

    nodal[..., 0] = rng.uniform(0.5, 2, nodal.shape[:-1])
    metric[..., [0, 2]] = rng.uniform(1, 2, (NX, NZ + 1, 2))
    metric[..., 1] = rng.uniform(-0.9, 0.9, (NX, NZ + 1))
    phi = run_field(exe, tmp_path, base, nodal, metric, charge)
    corners = real_corners(nodal[..., 0], metric, charge)
    np.testing.assert_allclose(phi, corners @ HATS.T, rtol=2e-11, atol=2e-17)
    # Extrapolate every cell independently, including both traces of the shifted lower face.
    np.testing.assert_allclose(phi @ np.linalg.inv(HATS.T), corners, rtol=2e-11, atol=2e-17)


def test_invalid_geometry(binaries, tmp_path):
    ny, exe, _ = binaries
    base, nodal, metric = geometry()
    charge = np.ones((NX, NZ, ny, 8))
    for j in (0, -1, np.nan, np.inf):
        nodal[-1, -1, -1, 0] = j
        with pytest.raises(subprocess.CalledProcessError, match="exit status 1") as err:
            run_field(exe, tmp_path, base, nodal, metric, charge)
        assert b"Jacobian" in err.value.stderr
    nodal[-1, -1, -1, 0] = 1
    for values in ((1, 1, 1), (1, 2, 1), (-1, 0, -1), (np.inf, 0, 1), (1, np.nan, 1)):
        metric[-1, -1] = values
        with pytest.raises(subprocess.CalledProcessError, match="exit status 1") as err:
            run_field(exe, tmp_path, base, nodal, metric, charge)
        assert b"metric" in err.value.stderr
