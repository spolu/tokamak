"""E10-SEP-B: a half-period phase control. Two old NT controls and four new branches."""

import hashlib
import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np
from forecast.exports import digest
from freerun import twins
from freerun.continuation import check_initial, verify_frame, verify_step

from e0 import noise
from e0.physics import MASS, moments

ORIGIN = 505
NT, PT = "00225", "00253"
SHAPES = {NT: -0.60, PT: 0.60}
JOBS = {"nt-phase": NT, "pt-d0": PT, "pt-d1": PT, "pt-phase": PT}


def deck(source):
    """Sole change to the E3 restart driver: opposite half-period offsets at the two ends."""
    text = twins.deck(source)
    for half, sign in (("-app", "-"), ("app", "+")):
        old = f"fout[0] = -app->r0/app->q0*alpha(r, {half}->Lz/2.0, 0.0, ctx);"
        if text.count(old) != 1:
            raise ValueError("Unrecognized parallel boundary")
        text = text.replace(old, old[:-1] + f" {sign} 0.5*app->Ly;")
    if (
        text.count(".aux_profile = bc_shift_func_lo") != 2
        or text.count(".aux_profile = bc_shift_func_up") != 2
    ):
        raise ValueError("Expected identical electron and ion callbacks")
    return text


def options(sid):
    return f"kappa=1.8,delta={SHAPES[sid]},energy_srcCORE=500000.0,max_run_time=0,sim_name=gkeyll_tcv_miller_scan_{sid}"


def clocks(sid, row):
    t = np.asarray([row["origin_s"], *row["targets_s"][: twins.LEADS]])
    frame = ORIGIN + np.arange(17)
    if (
        sid not in SHAPES
        or row["origin"] != ORIGIN
        or row["targets"][:16] != frame[1:].tolist()
        or row["revision"] != twins.REVISION[:12]
        or t.shape != (17,)
        or not np.all(abs(t - frame * 2e-6) < 0.05e-6)
        or not np.all(abs(np.diff(t) - 2e-6) < 0.1e-6)
    ):
        raise ValueError("Unexpected kinetic origin or observation clocks")
    if sid == NT:
        np.testing.assert_array_equal(t, twins.clocks(NT, row))
    return t


def members(sid):
    if sid != PT:
        raise ValueError("Use existing NT coefficients")
    return [k.replace(NT, PT) for k in twins.members(NT)]


def assemble(source, row):
    """Authenticate both native PT distributions against the archived moment fields."""
    times = clocks(PT, row)
    stem = f"gkeyll_tcv_miller_scan_{PT}-"
    archive = np.stack([twins.diagnostics(source, PT, ORIGIN + i, t) for i, t in enumerate(times)])
    jac, bmag = [
        twins.decode((source / (stem + k + ".gkyl")).read_bytes())[1]
        for k in ("jacobgeo", "bmag_corn")
    ]
    info = {}
    for species in ("elc", "ion"):
        key = f"{stem}{species}_{ORIGIN}.gkyl"
        path = source / key
        raw = path.read_bytes()
        h, f = twins.decode(raw)
        noise.check_frame(h, ORIGIN, times[0], twins.REVISION[:12], True)
        m, vmap = twins.decode((source / (stem + species + "_mapc2p_vel.gkyl")).read_bytes())
        if (m.lower, m.upper) != (h.lower[3:], h.upper[3:]):
            raise ValueError("Velocity-map support")
        dv = tuple(
            np.linspace(a, b, n + 1)[1] - a
            for a, b, n in zip(m.lower, m.upper, m.cells, strict=True)
        )
        fields = moments(f, vmap, dv, bmag, jac, MASS[species])
        errors = {}
        for moment in ("M0", "M1", "M2par", "M2perp"):
            ref = archive[0, twins.FIELDS.index(species + "_" + moment)]
            err = float(np.linalg.norm(ref - fields[moment]) / np.linalg.norm(ref))
            if not err < 1e-6:
                raise ValueError("Mismatch in native moment recovery: " + moment)
            errors[moment] = err
        if digest(path) != hashlib.sha256(raw).hexdigest():
            raise ValueError("Source changed")
        info[species] = {"key": key, "sha256": digest(path), "recovery": errors}
        del f, raw
    return archive, info


def run(
    binary: Path,
    folder: Path,
    sid,
    row,
    branch,
    copies,
    archive,
    std,
    guard,
    publish,
    log,
):
    """One single-rank process on a dedicated GPU, no resume and no post-hoc retiming."""
    if JOBS.get(("nt-" if sid == NT else "pt-") + branch) != sid:
        raise ValueError("Unapproved or previously completed branch")
    start = ORIGIN
    times = clocks(sid, row)
    binary = binary.resolve()
    # Only the child changes cwd. Keep the caller's path convention so the
    # publisher can derive the same branch key from a relative or absolute root.

    def sources():
        for entry in copies.values():
            if digest(folder / entry["key"]) != entry["sha256"]:
                raise ValueError("Modified distribution")

    sources()
    with (folder / "targets.txt").open("x") as out:
        out.writelines(f"{t:.17g}\n" for t in times)
    env = os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES="0", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    args = [str(binary), "-g", "-r", str(start), "-o", options(sid)]
    guard()
    wall = time.monotonic()
    records = []
    n = caps = 0
    now = times[0]
    with (
        (folder / "solver.log").open("x") as stream,
        subprocess.Popen(
            args,
            cwd=folder,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            stdin=subprocess.PIPE,
            text=True,
            bufsize=1,
        ) as proc,
    ):
        try:
            for line in proc.stdout:
                stream.write(line)
                lead = len(records)
                if line.startswith("TWIN step "):
                    if not 1 <= lead <= twins.LEADS:
                        raise ValueError("Step outside window")
                    n += 1
                    now, limited = verify_step(line, n, now, times[lead])
                    caps += int(limited)
                    if n % 25 == 0:
                        stream.flush()
                        guard()
                    if n == 1 or n % 250 == 0:
                        log(
                            branch,
                            "step",
                            n,
                            "us",
                            round(1e6 * (now - times[0]), 4),
                            "elapsed",
                            round(time.monotonic() - wall, 2),
                        )
                elif line.startswith("TWIN frame "):
                    guard()
                    if lead > twins.LEADS or now != times[lead]:
                        raise ValueError("Missing or extra output")
                    st = verify_frame(line, start + lead, now, n)
                    dg = twins.diagnostics(folder, sid, start + lead, now)
                    mean = dg[..., 0] / np.sqrt(8)
                    truth = archive[lead, ..., 0] / np.sqrt(8)
                    st.update(
                        lead=lead,
                        frame=start + lead,
                        time_s=float(now),
                        limited=caps,
                        wall_s=time.monotonic() - wall,
                        archive=twins.metrics(mean, truth, std),
                    )
                    if not lead:
                        st["relative_origin_rms"] = check_initial(mean, truth)
                    stream.flush()
                    path = folder / f"{lead:02}.npz"
                    with path.open("xb") as out:
                        np.savez(
                            out, dg=dg, info=json.dumps(st, allow_nan=False), sid=sid, branch=branch
                        )
                    with np.load(path, allow_pickle=False) as got:
                        np.testing.assert_array_equal(got["dg"], dg)
                    publish(path)
                    records.append(st)
                    log(
                        branch,
                        "verified",
                        lead,
                        "steps",
                        n,
                        "elapsed",
                        round(time.monotonic() - wall, 2),
                    )
                    guard()
                    proc.stdin.write(f"{start + lead}\n")
                    proc.stdin.flush()
            if proc.wait(timeout=45) != 0 or len(records) != len(times) or not n:
                raise RuntimeError("Incomplete Gkeyll continuation")
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=30)
    sources()
    publish(folder / "solver.log")
    return records
