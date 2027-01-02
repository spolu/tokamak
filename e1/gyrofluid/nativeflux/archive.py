"""Read the authenticated, paired GPU archive. Refuse incomplete or extra files."""

import io
import json
import tarfile
from pathlib import Path

import numpy as np

from forecast.exports import digest
from freerun.twins import decode
from gyrofluid import inputs, start
from gyrofluid.flux.score import rms
from gyrofluid.kinetic import measure, panel, readout
from gyrofluid.nativeflux import execute, stages
from gyrofluid.node import waves
from gyrofluid.spatial import cases
from gyrofluid.spatial.score import require

REV = "e317b4ec9dc3d7688385a401e9a27a98774de0bc"
PILOT = "4be5e13afe1637abe94be5eaf0e27def9ec71f1642b01903e191b465f22d55a6"
BASE = "a8cd9c6fb273debbd47bfe33e93cb0b40f9ff7e389099f66bd571f3304e4e510"
LOG = "339caa3f88bfa07776472cbcab4a7ab54fad0fcb6267485739026bb5b0e8caf0"
FIXED = ("jac.f64", "accepted.txt", "origin0.f64", "origin1.f64", "sites0.f64", "sites1.f64")


def roster(count):
    require(0 < count <= 1536, "unexpected step count")
    keys = {"runtime.json", "report.json"}
    for role in execute.ROLES:
        keys.add(role + "/solver.log")
        keys.update(f"{role}/{t:05}.tar" for t in execute.TAGS)
    keys.update(f"ledger/{name}" for name in FIXED)
    return keys | {f"ledger/block{i:02}.f64" for i in range((count + 31) // 32)}


def verify(folder, pin):
    inputs.guard(
        folder, folder / "ledger", folder / "stock", folder / "observed", Path(__file__).parent
    )

    def checked(name, sha):
        return readout.read_checked(folder / name, sha, 32 * 2**20)

    require(
        not folder.is_symlink() and not any(p.is_symlink() for p in folder.rglob("*")),
        "archive symlink",
    )
    index = json.loads(checked("index.json", pin))
    marker = json.loads((folder / "complete.json").read_bytes())
    require(
        marker["job"] == "panel"
        and marker["kind"] == "production"
        and marker["revision"] == index["revision"] == REV
        and marker["status"] == index["status"] == "complete"
        and marker["result_sha256"] == pin,
        "incomplete archive",
    )
    checked("worker.log", marker["log_sha256"])
    files = index["objects"]
    steps = checked("ledger/accepted.txt", files["ledger/accepted.txt"]["sha256"]).splitlines()
    require(set(files) == roster(len(steps)), "unexpected ledger files")
    require(
        {str(f.relative_to(folder)) for f in folder.rglob("*") if f.is_file()}
        == set(files) | {"index.json", "worker.log", "complete.json"},
        "unexpected archive entries",
    )
    for name, r in files.items():
        f = folder / name
        inputs.guard(f)
        require(
            not f.is_symlink()
            and f.stat().st_size == r["bytes"] <= 32 * 2**20
            and digest(f) == r["sha256"],
            "unverified file",
        )
    report = json.loads((folder / "report.json").read_bytes())
    runtime = json.loads((folder / "runtime.json").read_bytes())
    require(
        report["status"] == "complete"
        and not report["error"]
        and report["runtime"] == files["runtime.json"]["sha256"]
        and runtime["sha256"] == {"pilot": PILOT, execute.LIBRARY: panel.PINS[execute.LIBRARY]},
        "wrong runtime",
    )
    devices = execute.devices(runtime["gpus"])
    lanes = report["lanes"]
    require(
        set(lanes) == set(execute.ROLES) and len({r["pid"] for r in lanes.values()}) == 2,
        "execution roles",
    )
    logs = {}
    for i, role in enumerate(execute.ROLES):
        a = lanes[role]
        path = folder / role / "solver.log"
        require(
            a["complete"]
            and a["status"] == "complete"
            and a["resident"]
            and a["exit"] == 0
            and not a["error"]
            and a["argv"] == panel.command(*execute.CASE)
            and a["library"] == "base"
            and a["device"] == devices[i]
            and a["log"] == digest(path),
            "unmatched lane",
        )
        logs[role] = path.read_text()
        clock = execute.parse(logs[role])
        require(
            clock.samples == [(r["tag"], r["time_s"]) for r in a["samples"]]
            and clock.steps == a["steps"]
            and clock.calls == a["calls"]
            and clock.rhs == a["rhs"]
            and clock.now == a["last_s"],
            "inconsistent adaptive clock",
        )
        # The native progress prompt has no terminating newline on the first update.
        records = observer_lines(logs[role], i)
        require(
            ("OBS_END " in logs[role]) == bool(i)
            and (i or len(records) == 1)
            and "OBS_FAIL" not in logs[role],
            "wrong observer role",
        )
    return lanes, logs


def observer_lines(log, role):
    prompt = "Taking time-step at t = 0 mus ..."
    records = [s.removeprefix(prompt) for s in log.splitlines() if "OBS_" in s]
    require(
        all(s.startswith("OBS_") for s in records)
        and [s for s in records if s.startswith("OBS_LAYOUT ")] == [f"OBS_LAYOUT {role} 180288"],
        "role layout",
    )
    return records


def steps(text):
    data = np.array(
        [line.split()[1:] for line in text.splitlines() if line.startswith("STEP ")], float
    )
    require(
        data.ndim == 2
        and data.shape[1] == 5
        and np.isfinite(data).all()
        and np.array_equal(data[:, 0], np.arange(len(data)) + 1),
        "bad accepted clock",
    )
    return data


def compare(root, folder, pin, tables):
    inputs.guard(root, folder)
    lanes, logs = verify(folder, pin)
    old = root / "gf30g/post/packets"
    prefix = old / "00194-base"
    inputs.guard(prefix, old / "report.json", root / "inputs/v1/train/00194/core")
    history = json.loads(readout.read_checked(old / "report.json", BASE, 2**20))["lanes"][
        "00194-base"
    ]
    require(
        history["complete"]
        and history["resident"]
        and history["argv"] == panel.command(*execute.CASE)
        and history["log"] == LOG,
        "wrong replay",
    )
    old_text = readout.read_checked(prefix / "solver.log", LOG, 32 * 2**20).decode()
    accepted = steps(logs["observed"])
    baseline = steps(logs["stock"])
    prior = steps(old_text)
    prior = prior[: np.flatnonzero(prior[:, 4] == 6)[0] + 1]
    require(prior[-1, 1] == history["samples"][9]["time_s"], "historical frame five")
    pair_equal = (
        np.array_equal(accepted, baseline) and lanes["observed"]["rhs"] == lanes["stock"]["rhs"]
    )
    for name, a in [("stock", baseline), ("archive", prior)]:
        n = min(len(a), len(accepted))
        delta = abs(a[:n] - accepted[:n])
        tables["clocks"].append(
            {
                "versus": name,
                "observed": len(accepted),
                "steps": len(a),
                "compared_steps": n,
                "equal": int(np.array_equal(accepted, a)),
                "max_s": delta[:, 1].max(),
                "max_dt": delta[:, 2].max(),
                "max_suggested": delta[:, 3].max(),
            }
        )
    _, q = start.case_input(root, "00194")
    initial = start.denormalize(q, np.zeros(start.GRID)) / measure.SCALES[:, None, None, None]
    snapshots = {}
    archived = {}
    stock = {}
    drift = 0.0
    for i, tag in enumerate(execute.TAGS):
        samples = {}
        for role, base, lane in [
            ("observed", folder / "observed", lanes["observed"]),
            ("stock", folder / "stock", lanes["stock"]),
            ("archive", prefix, history),
        ]:
            record = lane["samples"][i]
            time = record["time_s"]
            require(record["tag"] == tag, "wrong tag")
            body = readout.read_checked(base / f"{tag:05}.tar", record["sha256"], 18 * 2**20)
            v = readout.decode_packet(body, tag, time, 24)
            require(np.isfinite(v).all(), "nonfinite diagnostic")
            # A division can collapse adjacent floats. Test unchanged coefficients before scaling.
            with tarfile.open(fileobj=io.BytesIO(body), mode="r:") as ar:
                raw = np.stack([decode(ar.extractfile(k).read())[1] for k in panel.names(tag)])
            samples[role] = (time, v, record["sha256"], raw)
            if not tag:
                measure.g0(v, initial)
            if tag <= 5:
                tables["validity"].append(
                    {"role": role, "frame": tag, "time_us": time * 1e6} | cases.check(v)
                )
        for trial, role in (("observed", "stock"), ("observed", "archive"), ("stock", "archive")):
            t, u, sha, raw_trial = samples[trial]
            time, v, h, raw_reference = samples[role]
            different = raw_trial != raw_reference
            exact = not different.any()
            if role == "stock":
                pair_equal = pair_equal and t == time and exact
            else:
                drift = max(drift, abs(t - time))
            err = abs(u - v)
            if tag <= 5:
                u11, v11 = [stages.harmonic(q[0, ..., 0], 1) for q in (u, v)]
                cosine, coherence, angle = waves.alignment(u11, v11)
                tables["replay_wave"].append(
                    {
                        "trial": trial,
                        "versus": role,
                        "frame": tag,
                        "trial_us": t * 1e6,
                        "reference_us": time * 1e6,
                        "trial_rms": rms(u11),
                        "reference_rms": rms(v11),
                        "amplitude_ratio": waves.gain(rms(u11), rms(v11)),
                        "cosine": cosine,
                        "coherence": coherence,
                        "phase_deg": angle,
                    }
                )
            for k, channel in enumerate(panel.FIELDS):
                tables["fields"].append(
                    {
                        "trial": trial,
                        "versus": role,
                        "tag": tag,
                        "field": channel,
                        "different": np.count_nonzero(different[k]),
                        "max_scaled": err[k].max(),
                        "relative_l2": np.linalg.norm(err[k]) / np.linalg.norm(v[k])
                        if np.any(v[k])
                        else None,
                    }
                )
            tables["replay"].append(
                {
                    "trial": trial,
                    "versus": role,
                    "tag": tag,
                    "time_us": t * 1e6,
                    "offset_us": (t - time) * 1e6,
                    "packet_equal": int(h == sha),
                    "fields_equal": int(exact),
                    "different": np.count_nonzero(different),
                    "max_scaled": err.max(),
                    "rms_scaled": np.sqrt(np.mean(err**2)),
                }
            )
        if tag in (4, 5):
            snapshots[tag] = samples["observed"][:2]
            archived[tag] = samples["archive"][:2]
            stock[tag] = samples["stock"][:2]
    for role, a in lanes.items():
        tables["runs"].append(
            {
                "role": role,
                "status": a["status"],
                "steps": a["steps"],
                "rhs": a["rhs"],
                "elapsed_s": a["elapsed_s"],
                "saves": len(a["samples"]),
                "last_us": a["last_s"] * 1.0e6,
            }
        )
    return snapshots, archived, stock, logs["observed"], accepted, bool(pair_equal), drift
