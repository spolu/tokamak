"""Instrument a disposable copy of the E3 solver. Never patch the reference tree."""

import argparse
import hashlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
FLUX = "gyrokinetic/zero/gk_collisionless_flux_cu.cu"
LBO = "gyrokinetic/zero/dg_updater_lbo_gyrokinetic.c"
PINS = {
    FLUX: "79cd1ac78d51d79dc3f34132bb28da2eecb1ea6239473590183e34e112a30801",
    LBO: "1bdd70dfa9629869ace5851767c56512cb1433ed60af6e02e7b80bbce56e4948",
    "bounded.c": "ad3347273681a983a6e5805b3d2aa1aceb9cfb0fac68777299ec4c8fbf2974e5",
}


def checked(path, key):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != PINS[key]:
        raise ValueError(f"Not the pinned E3 source: {key}")
    return raw.decode()


def once(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"Expected a single match for {old}")
    return source.replace(old, new)


def flux_source(source, benchmark):
    # The two grid-stride loops each assign one thread per phase-space index.
    # Keep kernel bodies and block sizes unchanged. No zero-block CUDA launches.
    if benchmark:
        marker = "// Host-side wrapper for gyrokinetic surface alpha calculation"
        source = once(source, marker, (HERE / "grid.h").read_text() + "\n" + marker)
        source = once(
            source,
            "  gkyl_gk_collisionless_flux_surf_conf_cu_kernel<<<",
            """  ++bench_flux_calls;
  gkyl_gk_collisionless_flux_surf_conf_cu_kernel<<<""",
        )
    for extent in ("phase_range->volume", "vpar_range.volume"):
        blocks = f"1 + ({extent} - 1) / GKYL_DEFAULT_NUM_THREADS"
        if benchmark:
            blocks = f"bench_grid ? ({blocks}) : {extent}"
        source = once(
            source,
            f"<<<{extent}, GKYL_DEFAULT_NUM_THREADS>>>",
            f"<<<{blocks}, GKYL_DEFAULT_NUM_THREADS>>>",
        )
    return source


def lbo_source(source):
    for part in ("drag", "diff"):
        call = f"  gkyl_hyper_dg_advance(lbo->{part}, update_rng, fIn, cflrate, rhs);"
        source = once(source, call, f'  nvtxRangePushA("LBO {part}");\n{call}\n  nvtxRangePop();')
    return "#include <nvtx3/nvToolsExt.h>\n" + source


def driver(source):
    start = source.index("/* Included by twins.deck")
    end = source.index("  gkyl_gyrokinetic_app_stat_write(app);", start)
    code = source[:start] + (HERE / "loop.h").read_text() + source[end:]
    return once(code, "#include <rt_arg_parse.h>", '#include <rt_arg_parse.h>\n#include "bench.h"')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="fresh disposable Gkeyll 6362e2a19fa5 checkout")
    parser.add_argument("--deck", type=Path, help="E3 bounded.c; omit to apply only the two grid fixes")
    args = parser.parse_args()
    flux = args.source / FLUX
    new = flux_source(checked(flux, FLUX), args.deck is not None)
    if args.deck:
        lbo = args.source / LBO
        profiled = lbo_source(checked(lbo, LBO))
        with (args.source / "pilot.c").open("x") as out:
            out.write(driver(checked(args.deck, "bounded.c")))
        lbo.write_text(profiled)
    flux.write_text(new)


if __name__ == "__main__":
    main()
