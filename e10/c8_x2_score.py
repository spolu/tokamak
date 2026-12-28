"""Authenticated X2 reductions. No partial-panel decisions or parameter selection."""

import argparse
import json
from pathlib import Path

import numpy as np
from forecast.exports import digest

from e0.physics import MASS

from . import c8_boundary as b
from . import c8_x1 as x
from . import c8_x1_run as prior
from . import c8_x1_score as one
from . import c8_x2 as two
from . import c8_x2_check as audit
from . import c8_x2_response as response
from .c8_x1 import need

REVISION = "8aaa50179325fbfe4c454dac36f351bbcd89abec"
PLAN = "192e352fac212db45b2cc586645b665b118fe647d4abd6bd8c13a915c61f216b"
RUNTIME = "1997e89a77631e347b8ab2c5d9570f0a85583cb54fa15c99c3df289ed09e1438"


def verify(folder):
    data = folder / "w01"
    receipt = json.loads((data / "results.json").read_bytes())
    marker = b.pinned(data / "complete.json", receipt["sha256"])
    need(
        marker["job"] == "panel"
        and marker["revision"] == REVISION
        and marker["frames"] == receipt["frames"] == 216
        and marker["status"] == receipt["status"] == "complete"
        and receipt["branches"] == 12
        and receipt["objects"] == 437
        and marker["count"] == 435
        and set(marker["files"]) == two.outputs()
        and digest(data / "worker.log") == marker["log_sha256"],
        "Incomplete or unverified panel",
    )
    for key, spec in marker["files"].items():
        f = data / key
        need(
            not f.is_symlink() and f.stat().st_size == spec["size"] and digest(f) == spec["sha256"],
            "Changed observation",
        )
    plan = b.pinned(folder / "plan.json", PLAN)
    refs = audit.references(folder, plan)
    bundle = b.pinned(folder / "binary.json", RUNTIME)
    runtime = json.loads((data / "runtime.json").read_bytes())
    pp = runtime["proof"]
    need(
        runtime == json.loads((data / "staged.json").read_bytes())
        and runtime["sources"]["plan.json"] == PLAN
        and runtime["sources"]["binary.json"] == RUNTIME
        and runtime["binary"] == bundle["sha256"]
        and runtime["job"] == "panel"
        and runtime["deck"] == plan["driver"]
        and runtime["arch"] == 90
        and runtime["library"] == bundle["manifest"]["libg0gyrokinetic.so"]["sha256"]
        and pp["solver"] == plan["solver"]
        and pp["revision"] == REVISION
        and pp["base_code"] == bundle["text"]
        and pp["original"] == bundle["manifest"]["restart"]["sha256"]
        and pp["x2"] == runtime["program"],
        "Incorrect executable",
    )
    for i, (uid, line) in enumerate(zip(runtime["devices"], runtime["gpus"], strict=True)):
        idx, name, cap, mem, device, _ = (col.strip() for col in line.split(","))
        need(
            int(idx) == i
            and uid == device
            and name.startswith("NVIDIA H100")
            and "PCIe" not in name
            and cap == "9.0"
            and 77000 < int(mem) < 84000,
            "GPU scope",
        )
    checks, records = audit.verify(data, refs)
    return refs, checks, records


def health(checks, records):
    rows = []
    for i, key in enumerate(two.KEYS):
        for rec in (checks[key], *records[key]):
            m = rec["metrics"]
            row = {
                "arm": key,
                "device": i % 8,
                **{
                    k: rec[k]
                    for k in ("tag", "time_s", "wall_s", "steps", "caps", "rhs", "stage2", "stage3")
                },
            }
            for k in ("face", "opposite", "minimum_density", "expected", "source_difference"):
                row[k] = m.get(k, "n/a")
            for k in ("gradient", "other", "phi", "vx", "vy", "mean_y_rms"):
                row[k] = max(m[a][k] for a in ("d0", "d1")) if k in m.get("d0", {}) else "n/a"
            row.update(
                dict(
                    zip(
                        ("ne_invalid", "ni_invalid", "pe_invalid", "pi_invalid"),
                        m["nonpositive"],
                        strict=True,
                    )
                )
            )
            rows.append(row)
    return rows


def series(data, key):
    return np.stack(
        [prior.read_observation(data / key / (tag + ".npz"))[0][..., 0] for tag in two.TAGS]
    ) / np.sqrt(8)


def rms(a):
    return float(np.sqrt(np.mean(a**2)))


def diagnostics(f, ref):
    vel = x.drift(f[8], ref)
    fields = {
        "density": f[:2].mean(0),
        "phi": f[8],
        "vx": vel[0],
        "vy": vel[1],
        "mean_vy": vel[1].mean(1),
    }
    for j, s in enumerate(response.SPECIES):
        pressure = f[j + 6] * MASS[s] / 2
        fields["p" + s[0]] = pressure
        fields["grad_p" + s[0]] = np.gradient(
            f[j + 6].mean(1) * MASS[s] / 2, ref["step"][0], axis=0
        )
    return fields


def field_rows(side, species, frames, ref):
    rows = []
    original = {}
    zones = {
        "target": x.PANEL,
        "shoulders": (np.r_[:4, 8:36], slice(None)),
        "whole": (slice(None), slice(None)),
    }
    for j, values in enumerate(zip(*frames, strict=True)):
        fields = [diagnostics(v, ref) for v in values]
        for field in fields[0]:
            for region, (ix, iz) in zones.items():

                def select(a, field=field, ix=ix, iz=iz):
                    v = a[field]
                    return v[ix, iz] if v.ndim == 2 else v[ix, :, iz]

                plus, minus, c0, c1 = map(select, fields)
                contrast = plus - minus
                mid = (c0 + c1) / 2
                initial = original.setdefault((field, region), contrast)
                tracking = field == "grad_p" + species[0]
                rows.append(
                    {
                        "side": side,
                        "species": species,
                        "lead": j,
                        "region": region,
                        "field": field,
                        "mean": float(contrast.mean()),
                        "pair_rms": rms(contrast),
                        "reference_rms": rms(mid),
                        "repeat_rms": rms(c0 - c1),
                        "midpoint_rms": rms((plus + minus) / 2 - mid),
                        "retention": response.divide(rms(contrast), rms(initial))
                        if tracking
                        else "n/a",
                        "alignment": response.divide(
                            np.sum(initial * contrast), x.norm(initial) * x.norm(contrast)
                        )
                        if tracking
                        else "n/a",
                    }
                )
    return rows


def sources(data, side):
    rows = []
    for j, tag in enumerate(two.TAGS):
        all_src = {
            arm: prior.read_observation(data / (side + "-" + arm) / (tag + ".npz"))[1]
            for arm in ("ep", "em", "ip", "im", "a0", "a1")
        }
        for sp in response.SPECIES:
            for i, src in enumerate(response.SPECIES):
                for m, quantity in enumerate(("density", "parallel_momentum", "hamiltonian")):
                    pp, mm, c0, c1 = [all_src[k][i] for k in (sp[0] + "p", sp[0] + "m", "a0", "a1")]
                    mid = (c0 + c1) / 2
                    scale = (
                        x.norm(mid[0]) * MASS[src] * (1e6 if i == 0 else 1e4)
                        if m == 1
                        else x.norm(mid[m])
                    )
                    rows.append(
                        {
                            "side": side,
                            "species": sp,
                            "lead": j,
                            "source": src,
                            "quantity": quantity,
                            "reference_norm": x.norm(mid[m]),
                            "scale": scale,
                            "separation": response.divide(x.norm(pp[m] - mm[m]), scale),
                            "repeat": response.divide(x.norm(c0[m] - c1[m]), scale),
                            "midpoint": response.divide(
                                x.norm((pp[m] + mm[m]) / 2 - mid[m]), scale
                            ),
                        }
                    )
    return rows


def amplitudes(side, sp, frames):
    z = np.stack([response.wave(f) for f in frames])
    rows = []
    for j in range(17):
        for mode, sl in response.MODES.items():
            pp, mm, c0, c1 = map(rms, abs(z[:, j, ..., sl]))
            rows.append(
                {
                    "side": side,
                    "species": sp,
                    "lead": j,
                    "mode": mode,
                    "plus": pp,
                    "minus": mm,
                    "a0": c0,
                    "a1": c1,
                }
            )
    return rows


def main(root, folder, out):
    def guard():
        b.guard(
            root,
            out,
            folder,
            folder / "w01",
            root / "inspect-c8/x2",
            Path(__file__).resolve().parents[1] / "results/E10/c8/x2",
        )

    guard()
    refs, checks, records = verify(folder)
    data = folder / "w01"
    tables = {
        "audit": health(checks, records),
        "response": [],
        "replication": [],
        "fields": [],
        "sources": [],
        "amplitudes": [],
    }
    for side in x.SID:
        guard()
        ref = refs[side]
        _, frozen = one.frozen(root, {side: {**ref, "times": ref["times"][:2]}}, side)
        a = [series(data, side + "-" + arm) for arm in ("a0", "a1")]
        for sp in response.SPECIES:
            guard()
            frames = [series(data, side + "-" + sp[0] + s) for s in ("p", "m")] + a
            rows, first = response.measure(side, sp, frames, ref, frozen[sp])
            tables["response"].extend(rows)
            tables["replication"].extend(first)
            tables["fields"].extend(field_rows(side, sp, frames, ref))
            tables["amplitudes"].extend(amplitudes(side, sp, frames))
        tables["sources"].extend(sources(data, side))
    summary = response.decisions(tables["response"])
    summary["replication"] = {
        label: one.decision([r for r in tables["replication"] if r["weights"] == label])
        for label in ("new", "X1")
    }
    guard()
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    for key, rows in tables.items():
        b.dump(out, key, rows)
    b.src.write_json(out, "summary.json", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "folder", "out"):
        parser.add_argument(name, type=Path)
    main(**vars(parser.parse_args()))
