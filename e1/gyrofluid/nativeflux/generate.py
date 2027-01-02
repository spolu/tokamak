"""Generate private observer shims from authenticated Gkeyll sources. Never modify the library."""

import argparse
import re
from pathlib import Path

from gyrofluid.kinetic import variant

RK = "1fdf5a26440f109ca567f84f6cf3f243c8ff8130a225802e66667463223a6276"
FACE = "26a0f66dcf52ae43eb7298f404c4df88bc1fd7c3c708245d672a07dfeec7645c"
VOLUME = "f65b84ff488b1ea058a505e0d9ffb905c31f746a24f748ce00c06d660add8535"
SLOTS = (0, 1, 2, 3, 6, 7, 8, 16)


def driver(raw):
    text = variant.deck(raw)
    text = variant.once(
        text,
        "if (trig_write_conf.curr >= 9 || (!app_args.use_gpu && step==1))",
        "if (trig_write_conf.curr >= 6)",
    )
    marker = "    struct gkyl_update_status status = gkyl_gyrokinetic_update(app, dt);"
    text = variant.once(
        text,
        marker,
        """    if (step==1) check_layout(app);
    if (trig_write_conf.curr==5) arm_trace(app, step);
"""
        + marker
        + """
    if (trig_write_conf.curr==5) commit_trace(app, step, status);""",
    )
    text = variant.once(
        text, '      printf("COLD_END', '      finish_trace(app);\n      printf("COLD_END'
    )
    return '#include "observe.h"\n' + text


def stages(raw):
    text = variant.checked(raw, RK)
    text = variant.once(text, "gyrokinetic_update_ssp_rk3(", "observed_rk3(")
    marker = "  gyrokinetic_rhs(app, tcurr, dt, fin, fout, bflux_out, fin_neut, fout_neut, bflux_out_neut, st);"
    return variant.once(text, marker, marker + "\n  sample_stage(app, tcurr, dt, fin, fout, st);")


def face(raw):
    # Copy only the pinned diagnostic expression. The solver still calls its own GPU kernel.
    text = variant.checked(raw, FACE)
    text = variant.once(
        text,
        "GKYL_CU_DH double gk_collisionless_flux_surfx_3x2v_ser_p1(",
        "static double observed_x(",
    )
    text = variant.once(
        text,
        "double* GKYL_RESTRICT flux_surf)",
        "double* GKYL_RESTRICT flux_surf, double *speed, double *jump, double *center)",
    )
    if re.search(r"jacobgeo_rat_surf[LR]\[", text):
        raise ValueError("new Jacobian input")
    for i in range(24):
        marker = f"  flux_surf_nodal[{i}] = alpha_quad*Jfavg_quad - fabs(alpha_quad)*Jfjump_quad;"
        text = variant.once(
            text,
            marker,
            marker
            + f"\n  speed[{i}] = fabs(alpha_quad); jump[{i}] = -Jfjump_quad; center[{i}] = alpha_quad*Jfavg_quad;",
        )
    return text


def volume(raw):
    # Slice exactly those volume rows that enter M0. x, y and z contributions
    # share the native input distribution; v_parallel has no volume row in M0.
    text = variant.checked(raw, VOLUME)
    text = variant.once(text, "#include <gkyl_dg_gyrokinetic_kernels.h>", "")
    text = variant.once(
        text, "GKYL_CU_DH double dg_gyrokinetic_vol_3x2v_ser_p1(", "static double observed_volume("
    )
    out = []
    counts = [0] * 3
    for line in text.splitlines():
        if "double alphavpar[" in line:
            break
        match = re.match(r"  out\[(\d+)\] \+= ", line)
        if match:
            index = int(match[1])
            if index not in SLOTS:
                continue
            axes = set(re.findall(r"alpha([xyz])\[", line))
            if len(axes) != 1:
                raise ValueError("mixed volume row")
            axis = "xyz".index(axes.pop())
            counts[axis] += 1
            line = line.replace(f"out[{index}]", f"out[{axis * 8 + SLOTS.index(index)}]")
        out.append(line)
    if counts != [4, 4, 4]:
        raise ValueError("missing volume rows")
    return "\n".join(out) + "\n  return 0.;\n}\n"


def build(source, deck, dest):
    gk = source / "gyrokinetic"
    files = {
        "driver.c": driver(deck.read_bytes()),
        "stages.inc": stages((gk / "apps/gyrokinetic_update_ssp_rk3.c").read_bytes()),
        "face.inc": face(
            (
                gk / "ker/gk_collisionless_flux/gk_collisionless_flux_surfx_3x2v_ser_p1.c"
            ).read_bytes()
        ),
        "volume.inc": volume(
            (gk / "ker/dg_gyrokinetic/dg_gyrokinetic_vol_3x2v_ser_p1.c").read_bytes()
        ),
    }
    dest.mkdir(exist_ok=False)
    for name, value in files.items():
        (dest / name).write_text(value)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "deck", "dest"):
        cli.add_argument(key, type=Path)
    a = cli.parse_args()
    build(a.source, a.deck, a.dest)
