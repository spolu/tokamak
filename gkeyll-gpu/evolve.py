"""Prepare the matched evolution build in a disposable, diffusion-enabled kit."""

import argparse
import hashlib
from pathlib import Path

from instrument import FLUX, LBO, PINS, checked, driver, once

CUDA = "gyrokinetic/zero/dg_lbo_gyrokinetic_diff_cu.cu"
CUDA_PIN = "5e066866494824536afbb8108078d7763fbdefedf745348832122b16091fa971"


def combined_flux(src):
    # This digest includes the pinned wrapper plus the H100-01 instrumentation.
    if (
        hashlib.sha256(src.encode()).hexdigest()
        != "de9783089991295b33f3050eeb46ef9e947e12640cb38a755f68f9c31b312e96"
    ):
        raise ValueError("unexpected pilot grid wrapper")
    src = once(src, "void gkyl_gk_collisionless_flux_surf_cu(", "static void launch_flux(int small, ")
    src = once(src, "  ++bench_flux_calls;\n", "").replace("bench_grid ?", "small ?")
    return src + '\n#include "grid_live.cuh"\n'


def evolution_driver(deck, combined=False):
    src = driver(deck)
    src = once(
        src,
        '#include "bench.h"',
        """#include "bench.h"
extern void miller_begin(int, const struct gkyl_dg_updater_collisions *,
  const struct gkyl_dg_updater_collisions *);
extern void miller_report(void);""",
    )
    src = once(
        src,
        "mode < 0 || mode > 1 || !(limit == 0 || limit == 12 || limit == 40)",
        "!(((mode == 10 || mode == 11) && limit == 0) || (mode == 12 && limit == 12))",
    )
    src = once(
        src,
        "int warm = limit ? 8 : 0, count = 0;",
        """int warm = 0, count = 0;
  miller_begin(mode, app->species[0].lbo.coll_slvr, app->species[1].lbo.coll_slvr);""",
    )
    if src.count("snapshot(app, mode)") != 3:
        raise ValueError("unexpected grid dispatch")
    if combined:
        src = once(
            src,
            "extern void miller_report(void);",
            "extern void miller_report(void);\nextern void grid_begin(int);\nextern void grid_report(void);",
        )
        src = once(src, "mode == 10 || mode == 11", "mode == 20 || mode == 21")
        src = once(src, "(mode == 12 && limit == 12)", "(mode == 22 && limit == 12)")
        src = once(src, "miller_begin(mode,", "grid_begin(mode);\n  miller_begin(mode == 22 ? 12 : 11,")
    src = src.replace(
        "snapshot(app, mode)", "snapshot(app, mode != 20)" if combined else "snapshot(app, 0)"
    )
    after = "\n  miller_report();" + ("\n  grid_report();" if combined else "")
    src = once(src, "report(&first, &last);", "report(&first, &last);" + after)
    # The wall score ends at the same nine diagnostics as the launch pilot.
    return once(
        src,
        '  printf("PILOT done %d %.17g\\n", output, t_curr);\n  fflush(stdout);',
        """  printf("PILOT done %d %.17g\\n", output, t_curr);
  fflush(stdout);
  if (!limit) {
    for (int i = 0; i < 2; ++i) gkyl_gyrokinetic_app_write_species(app, i, t_curr, output);
  }""",
    )


def updater(src):
    # Accept build_diffusion.sh alone or the same kit after build_replay.sh.
    if '#include "replay.h"' in src:
        src = once(src, '#include "replay.h"\n', "")
        src = once(src, "  screen_diffusion(lbo, update_rng, fIn, cflrate, rhs);\n", "")
    original = src.removeprefix("#include <nvtx3/nvToolsExt.h>\n")
    for part in ("drag", "diff"):
        original = once(original, f'  nvtxRangePushA("LBO {part}");\n', "")
        original = original.replace("  nvtxRangePop();\n", "", 1)
    if hashlib.sha256(original.encode()).hexdigest() != PINS[LBO]:
        raise ValueError("unexpected LBO updater")
    src = once(src, "#include <gkyl_util.h>", '#include <gkyl_util.h>\n#include "evolution.h"')
    return once(src, "gkyl_hyper_dg_advance(lbo->diff,", "miller_advance(lbo,")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("deck", type=Path)
    p.add_argument("--combined", action="store_true", help="compare direct vs direct + smaller grids")
    args = p.parse_args()
    deck = checked(args.deck, "bounded.c")
    flux = combined_flux(Path(FLUX).read_text()) if args.combined else None
    new = updater(Path(LBO).read_text())
    cu = Path(CUDA).read_text()
    suffix = '\n#include "diffusion.cuh"\n'
    if (
        not cu.endswith(suffix)
        or hashlib.sha256(cu.removesuffix(suffix).encode()).hexdigest() != CUDA_PIN
    ):
        raise ValueError("expected a pinned diffusion-enabled CUDA unit")
    with Path("evolution.c").open("x") as out:
        out.write(evolution_driver(deck, args.combined))
    if flux:
        Path(FLUX).write_text(flux)
    Path(CUDA).write_text(cu + '#include "audit.cuh"\n')
    Path(LBO).write_text(new)


if __name__ == "__main__":
    main()
