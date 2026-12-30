"""Generate a bounded cold-start diagnostic from the pinned TCV input, not a restart."""

import argparse
import hashlib
from pathlib import Path

REV = "75c25360e3deae1c3209b9c8ba1b8a197560d170"
TAR = "a25b5dc2b8a6ea596a9b7785d9f1173a02050df80f3548eadb3400202194afb5"
DECK = "b58c95e88161155d815a3de3e1538117fdb92b7b8b644cdabd8d505e35e659c8"
REDIST = "95abaa637d3acdf211837ad8323d7c3a58decef243af990281c56a1ea5a6b128"
SURFACES = {
    "gk_geometry_mapc2p.c": "823f2dffcc12eb12250e9afed55344084b06feca8661a1aaeed8c8fe873d5284",
    "calc_metric.c": "9e6e694019c3efd84f671df962fdda4f58b98e3444e451b48a56e158ffa55ce5",
}
ARMS = ("base", "seam", "wall", "y48", "shift")


def options(sid, arm):
    if sid not in ("00194", "00222") or arm not in ARMS:
        raise ValueError("outside kinetic control panel")
    delta = "-0.6" if sid == "00194" else "0.6"
    spec = f"kappa=1.7,delta={delta},energy_srcCORE=1000000.0,max_run_time=0,sim_name=tcv"
    return ["-y", "48" if arm == "y48" else "24", "-o", spec]


def once(text, old, new):
    if text.count(old) != 1:
        raise ValueError("unexpected source context")
    return text.replace(old, new)


def checked(raw, digest):
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError("input drift")
    return raw.decode()


def deck(raw):
    text = checked(raw, DECK)
    text = once(text, "sim_name=%s", "sim_name=%127s")
    text = once(text, "&ctx.max_run_time, &ctx.sim_name);", "&ctx.max_run_time, ctx.sim_name);")
    # Keep physical t_end, diagnostics, initial request and adaptive path unchanged.
    marker = "  // Check if --write-ctx flag was provided"
    text = once(
        text,
        marker,
        r"""
  if (app_args.is_restart) return 40;
  const char *arm = getenv("TCV_ARM");
  if (!arm || (strcmp(arm,"base") && strcmp(arm,"wall") && strcmp(arm,"shift") &&
      strcmp(arm,"seam") && strcmp(arm,"y48"))) return 41;
  if (!strcmp(arm,"shift")) ctx.center_srcCORE[0] = ctx.x_min + .015;
  if (ctx.energy_srcCORE != 1.e6 || ctx.kappa != 1.7 || fabs(ctx.delta) != 0.6 ||
      ctx.max_run_time != 0. || strcmp(ctx.sim_name,"tcv")) return 42;
"""
        + marker,
    )
    marker = "  gk->field = field;"
    text = once(
        text,
        marker,
        r"""  if (!strcmp(arm,"wall")) field.poisson_bcs[0].type = GKYL_BC_GK_FIELD_NEUMANN;
  if (cells_x[0]!=36 || cells_x[1]!=(strcmp(arm,"y48")?24:48) || cells_x[2]!=16 ||
      cells_v[0]!=12 || cells_v[1]!=8 || field.poisson_bcs[0].dir!=0 ||
      field.poisson_bcs[0].edge!=GKYL_LOWER_EDGE) return 43;
  printf("COLD %s %d %d %d %d %d %d %.17g %.17g %.17g %d %.17g\n", arm,
    app_args.use_gpu, cells_x[0],cells_x[1],cells_x[2],cells_v[0],cells_v[1],
    ctx.delta,ctx.energy_srcCORE,ctx.center_srcCORE[0],
    (int)field.poisson_bcs[0].type,ctx.final_time);
  fflush(stdout);
"""
        + marker,
    )
    marker = "    if (dt_init < 0.0) {"
    text = once(
        text,
        marker,
        r"""    printf("STEP %ld %.17g %.17g %.17g %d\n", step,t_curr,status.dt_actual,
      status.dt_suggested,trig_write_conf.curr);
    if (step==1 || step==10 || step==50 || step==100) {
      // Only additional observations: native moment and potential writers. The
      // four tags are disjoint from normal output frames 0 through 8.
      int tag = 10000 + (int)step;
      gkyl_gyrokinetic_app_write_field(app,t_curr,tag);
      for (int s=0; s<2; ++s) gkyl_gyrokinetic_app_write_species_mom(app,s,t_curr,tag);
    }
    fflush(stdout);
    if (trig_write_conf.curr >= 9 || (!app_args.use_gpu && step==1)) {
      printf("COLD_END %ld %.17g %d\n",step,t_curr,trig_write_conf.curr);
      fflush(stdout);
      break;
    }
"""
        + marker,
    )
    return "#include <stdlib.h>\n#include <string.h>\n" + text


def centered(raw, name):
    """Use the interior y stencil on the two y faces. Leave x and z unchanged."""
    text = checked(raw, SURFACES[name])
    replacements = 0
    for line in text.splitlines(keepends=True):
        if "if((ia ==" in line and "AL_IDX" in line and "dir==1" in line:
            text = once(text, line, line.replace("if((ia ==", "if(0 && (ia =="))
            replacements += 1
    if replacements != 2:
        raise ValueError("expected exactly two y bounds")
    return text


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("driver", "center"))
    p.add_argument("path", type=Path)
    args = p.parse_args()
    if args.action == "driver":
        print(deck(args.path.read_bytes()), end="")
    else:
        for unit in SURFACES:
            source = args.path / "gyrokinetic/zero" / unit
            source.write_text(centered(source.read_bytes(), unit))
