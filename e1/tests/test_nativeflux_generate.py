"""Reject wrong kernel inputs before building observation code."""

import hashlib

import pytest

from gyrofluid.kinetic import variant
from gyrofluid.nativeflux import generate


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


@pytest.mark.parametrize("func", [generate.driver, generate.face, generate.volume, generate.stages])
def test_kernel_pin(func):
    with pytest.raises(ValueError, match="input drift"):
        func(b"")


def test_face_sites(monkeypatch):
    raw = (
        "GKYL_CU_DH double gk_collisionless_flux_surfx_3x2v_ser_p1(double* GKYL_RESTRICT flux_surf)\n"
        + "".join(
            f"  flux_surf_nodal[{i}] = alpha_quad*Jfavg_quad - fabs(alpha_quad)*Jfjump_quad;\n"
            for i in range(24)
        )
    ).encode()
    monkeypatch.setattr(generate, "FACE", digest(raw))
    text = generate.face(raw)
    assert text.count("= -Jfjump_quad;") == 24 and text.count("flux_surf_nodal[") == 24
    bad = raw + raw.splitlines(keepends=True)[-1]
    monkeypatch.setattr(generate, "FACE", digest(bad))
    with pytest.raises(ValueError):
        generate.face(bad)


def test_m0_volume_rows(monkeypatch):
    lines = [
        "#include <gkyl_dg_gyrokinetic_kernels.h>",
        "GKYL_CU_DH double dg_gyrokinetic_vol_3x2v_ser_p1(",
    ]
    for key, slots in zip("xyz", [(1, 6, 7, 16), (2, 6, 8, 16), (3, 7, 8, 16)], strict=True):
        for k in (*slots, 31):
            lines.append(f"  out[{k}] += alpha{key}[0];")
    raw = "\n".join(lines + ["  double alphavpar[48];", "  out[9] += alpha[0];"]).encode()
    monkeypatch.setattr(generate, "VOLUME", digest(raw))
    code = generate.volume(raw)
    assert code.count("out[") == 12 and "out[23] += alphaz[0]" in code
    assert "out[31]" not in code and "alphavpar" not in code


def test_single_rhs_tap(monkeypatch):
    marker = "  gyrokinetic_rhs(app, tcurr, dt, fin, fout, bflux_out, fin_neut, fout_neut, bflux_out_neut, st);"
    raw = (marker + "\n" + "gyrokinetic_update_ssp_rk3(").encode()
    monkeypatch.setattr(generate, "RK", digest(raw))
    result = generate.stages(raw)
    assert result.startswith(marker + "\n  sample_stage(") and result.endswith("observed_rk3(")
    assert variant.REV.startswith("75c25360e3de")
