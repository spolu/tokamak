"""Standalone assembly and one-frame driver for E0-noise-floor. Standard library only."""

import argparse
import hashlib
import json
import os
import subprocess
import time
from pathlib import Path

INPUT_SHA = "b58c95e88161155d815a3de3e1538117fdb92b7b8b644cdabd8d505e35e659c8"
STEM = "gkeyll_tcv_miller_scan_00193"
REVISIONS = {25: "75c25360e3de", 125: "75c25360e3de", 550: "6362e2a19fa5"}

# The stock restart trigger first writes frame k *after* one solver update. Instead,
# observe the actual starting state, then cap the final dt at the native target time.
LOOP = r"""
  if (!app_args.is_restart || !app_args.use_gpu || app_args.use_mpi ||
      frame_curr != app_args.restart_frame ||
      !(frame_curr == 25 || frame_curr == 125 || frame_curr == 550) ||
      !getenv("E0_START") || !getenv("E0_END")) return 31;
  t_end = strtod(getenv("E0_END"), NULL);
  if (t_curr != strtod(getenv("E0_START"), NULL) ||
      !(t_end-t_curr > 1.8e-6 && t_end-t_curr < 2.2e-6)) return 32;

  gkyl_gyrokinetic_app_write_field(app, t_curr, frame_curr);
  for (int s=0; s<2; ++s) gkyl_gyrokinetic_app_write_species_mom(app, s, t_curr, frame_curr);
  double dt = t_end-t_curr;
  long step = 0;
  while (t_curr < t_end) {
    if (++step > 5000 || !(dt > 0)) return 33;
    struct gkyl_update_status status = gkyl_gyrokinetic_update(app, fmin(dt, t_end-t_curr));
    if (!status.success || !(status.dt_actual > 0 && status.dt_actual <= t_end-t_curr)) return 34;
    t_curr += status.dt_actual;
    dt = status.dt_suggested;
    if (step == 1 || step%25 == 0) {
      printf("E0 step %ld t=%.17g dt=%.17g\n", step, t_curr, status.dt_actual);
      fflush(stdout);
    }
  }
  if (t_curr != t_end) return 35;
  gkyl_gyrokinetic_app_write_field(app, t_curr, frame_curr+1);
  for (int s=0; s<2; ++s) gkyl_gyrokinetic_app_write_species_mom(app, s, t_curr, frame_curr+1);
  printf("E0 reached target %d %ld %.17g\n", frame_curr+1, step, t_curr);
"""


def deck(source):
    if hashlib.sha256(source).hexdigest() != INPUT_SHA:
        raise ValueError("Wrong scan input")
    # The published deck passes a pointer to the entire name array to %s.
    text = (
        source.decode()
        .replace("sim_name=%s", "sim_name=%127s")
        .replace("&ctx.max_run_time, &ctx.sim_name);", "&ctx.max_run_time, ctx.sim_name);")
    )
    start = text.index("  // Create triggers for IO.")
    end = text.index("  gkyl_gyrokinetic_app_stat_write(app);", start)
    return "#include <stdlib.h>\n" + text[:start] + LOOP + text[end:]


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def assemble(source, dest, recipe, patch=None):
    """Reconstitute the tested byte stream without any floating-point arithmetic."""
    if source.is_symlink() or not source.is_file() or source.stat().st_size > 510_000_000:
        raise ValueError("Invalid checkpoint")
    raw = source.read_bytes()
    if patch is not None:
        if patch.is_symlink() or sha(patch) != recipe["patch_sha256"] or recipe["mode"] not in (4, 15):
            raise ValueError("Bad replacement mode or digest")
        data = patch.read_bytes()
        raw = bytearray(raw)
        cursor = previous = 0
        for offset, count in recipe["blocks"]:
            end = offset + count * 48 * 8
            if offset <= previous or count <= 0 or end > len(raw):
                raise ValueError("Invalid MPI block")
            block = memoryview(raw)[offset:end].cast("Q")
            block[recipe["mode"] :: 48] = memoryview(data)[cursor : cursor + count * 8].cast("Q")
            cursor += count * 8
            previous = end
        if cursor != len(data):
            raise ValueError("Bad replacement length")
    if hashlib.sha256(raw).hexdigest() != recipe["sha256"]:
        raise ValueError("Incorrect reconstructed checkpoint")
    with dest.open("xb") as f:
        f.write(raw)
        f.flush()
        os.fsync(f.fileno())
    dest.chmod(0o400)
    if sha(dest) != recipe["sha256"]:
        raise ValueError("Checkpoint readback mismatch")


def launch(root, origin, branch, *, timeout_s=3000):
    if origin not in REVISIONS or branch not in ("A", "B", "C") or not 1 <= timeout_s <= 10800:
        raise ValueError("Invalid case or timeout")
    root = root.resolve()
    inputs = root / "inputs"
    plan = json.loads((inputs / "plan.json").read_bytes())
    if (plan["id"], plan["controls"]) != ("00193", [1.7, -0.6, 0.5]):
        raise ValueError("Unexpected pilot or controls")
    (case,) = [r for r in plan["cases"] if (r["origin"], r["branch"]) == (origin, branch)]
    rev = REVISIONS[origin]
    t0, t1 = case["times_s"]
    if case["revision"] != rev or not (abs(t0 - origin * 2e-6) <= 1e-7 and 1.8e-6 < t1 - t0 < 2.2e-6):
        raise ValueError("Unexpected revision or clock")
    out = root / "runs" / f"{origin}-{branch}"
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    for species in ("elc", "ion"):
        name = f"{STEM}-{species}_{origin}.gkyl"
        source = root / "native" / name
        if sha(source) != plan["sha256"][name]:
            raise ValueError("Source checkpoint changed")
        recipe = case["sources"][species]
        patch = None
        if branch != "A":
            patch = inputs / f"{species}_{origin}.{branch}.bin"
            if patch.name != recipe["patch"] or recipe["mode"] != {"B": 4, "C": 15}[branch]:
                raise ValueError("Wrong branch")
        assemble(source, out / name, recipe, patch)
    binary = root / rev / "restart"
    env = os.environ.copy()
    env.update(E0_START=repr(t0), E0_END=repr(t1), OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    env["LD_LIBRARY_PATH"] = f"{root / rev}:{root / 'lib'}:" + env.get("LD_LIBRARY_PATH", "")
    options = f"kappa=1.7,delta=-0.6,energy_srcCORE=500000.0,max_run_time=0,sim_name={STEM}"
    start = time.monotonic()
    with (out / "solver.log").open("xb") as log:
        subprocess.run(
            [binary, "-g", "-r", str(origin), "-o", options],
            cwd=out,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
            timeout=timeout_s,
        )
    elapsed = time.monotonic() - start
    (reached,) = [
        s for s in (out / "solver.log").read_text().splitlines() if s.startswith("E0 reached target ")
    ]
    frame, count, actual = reached.split()[-3:]
    if int(frame) != origin + 1 or float(actual) != t1 or not 1 <= int(count) <= 5000:
        raise ValueError("Missing exact endpoint")
    files = {f.name: sha(f) for f in out.glob("*.gkyl") if f.name.startswith(STEM + "-")}
    for species in ("elc", "ion"):
        if files[f"{STEM}-{species}_{origin}.gkyl"] != case["sources"][species]["sha256"]:
            raise ValueError("Solver overwrote restart")
    receipt = {
        "case": case,
        "wall_s": elapsed,
        "steps": int(count),
        "binary": sha(binary),
        "files": files,
    }
    with (out / "reached.json").open("x") as f:
        json.dump(receipt, f, allow_nan=False, sort_keys=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    build = sub.add_parser("deck")
    build.add_argument("source", type=Path)
    build.add_argument("output", type=Path)
    run = sub.add_parser("run")
    run.add_argument("root", type=Path)
    run.add_argument("origin", type=int, choices=REVISIONS)
    run.add_argument("branch", choices=("A", "B", "C"))
    run.add_argument("--timeout-s", type=int, default=3000)
    args = parser.parse_args()
    if args.action == "deck":
        result = deck(args.source.read_bytes())
        with args.output.open("x") as f:
            f.write(result)
    else:
        launch(args.root, args.origin, args.branch, timeout_s=args.timeout_s)
