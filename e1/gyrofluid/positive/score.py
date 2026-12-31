"""Receipt-bound scoring for pressure-limited trajectories."""

from pathlib import Path

from gyrofluid import inputs, response
from gyrofluid.geometric import chart
from gyrofluid.geometric import score as matched
from gyrofluid.ladder.cases import verify
from gyrofluid.limiter import run
from gyrofluid.positive import ledger
from gyrofluid.spatial.score import require

REV = "05f81f498f41abd784cfa30bd7253113c9301db2"
PIN = "15a7029031eb524375a734c7a71d5d9402ee0330c127b64a0064eae6b6559c10"
COLUMNS = ("run", "ny", "frame", "arm", "moments", "steps")


def key(row):
    return tuple(row[k] for k in COLUMNS)


def archive(job):
    files, code, folder, jobs = matched._archive(job, REV, PIN)
    text = (folder.parent / "worker.log").read_text().splitlines()
    expected = {run.name(j) for j in jobs}
    require(
        [line for line in text if line.startswith("moment order ")]
        == ["moment order 4 36", "moment order 6 76"],
        "cohort headers",
    )
    require(text.count("preflight complete 112") == 1, "missing preflight")
    order = 0
    underway = set()
    for line in text:
        if line.startswith("moment order "):
            require(
                not underway
                and line == ("moment order 4 36" if not order else "moment order 6 76"),
                "cohort order",
            )
            order = int(line.split()[2])
        elif line.startswith("start "):
            name = line.split()[1]
            require(name in expected and int(name.split("_")[4]) == order, "order mismatch")
            expected.remove(name)
            underway.add(name)
        elif line.startswith("end "):
            name = line.split()[1]
            require(name in underway, "unexpected completion")
            underway.remove(name)
    require(not expected and not underway, "incomplete worker log")
    return files, code, folder, jobs


def history(row, details):
    row["saved_pass"] = row["screen_pass"]
    row["saved_active_pass"] = row["active_pass"]
    row["screen_pass"] = int(row["saved_pass"] and not details["corner"])
    row["active_pass"] = int(row["saved_active_pass"] and not details["active"])
    row["fixed_P_pass"] = int(row["screen_pass"] and not details["exchange"])
    row["marginal_pass"] = int(
        row["fixed_P_pass"] and not details["energy"] and not details["joint"]
    )
    row["untouched_pass"] = int(
        row["marginal_pass"] and not details["mixed"] and not details["third"]
    )
    require(row["screen_pass"] <= row["active_pass"], "trace order")


def reduce(root, job, dest):
    inputs.guard(root, job, dest, Path(__file__).parent)
    info = archive(job)
    _, _, folder, _ = info
    out = matched.collect(root, job, dest, info)
    coeff = {}
    for sid in ("00194", "00222"):
        base, *_ = verify(root, sid)
        coeff[sid] = chart.nodal(base)[..., 0]
    baseline = {key(r): r["kinetic"] + r["field"] for r in out["trace"] if not r["step"]}
    require(len(baseline) == 112, "starting states")
    stages = []
    examples = []
    activity = []
    passed = set()
    failures = {key(r): r for r in out["stops"]}
    for row in out["runs"]:
        trial = key(row)
        labels = dict(zip(COLUMNS, trial, strict=True))
        sid, ny, _, _, width, steps = trial
        if row["status"] == "rejected":
            for k in (
                "saved_pass",
                "saved_active_pass",
                "fixed_P_pass",
                "marginal_pass",
                "untouched_pass",
            ):
                row[k] = None
            continue
        path = folder / run.name(trial)
        inputs.guard(path)
        log = (path / "run.log").read_text()
        done = row["status"] == "complete"
        it = steps if done else row["stop_step"]
        ledger.schedule([r["step"] for r in out["trace"] if key(r) == trial], it)
        records, witnesses = ledger.read(log, width, ny, it, done, coeff[sid], failures.get(trial))
        details = ledger.activity(records, baseline[trial])
        history(row, details)
        if row["screen_pass"]:
            passed.add(trial)
        stages.extend(labels | r for r in records)
        examples.extend(labels | r for r in witnesses)
        activity.append(
            labels | {"accepted_steps": it, "initial_energy": baseline[trial]} | details
        )
        require(not row["gram_hits"], "post-limiter Gram violation")
    flags = {key(a): a["strict_step"] for a in activity}
    for r in out["trace"]:
        first = flags[key(r)]
        # Proposal i is a substage of the update starting from saved state i.
        r["prior_stage_flag"] = int(first is not None and r["step"] > first)
    for r in out["gains"]:
        r["screened_hit"] = int(key(r) in passed and bool(r["inside_band"]))
    output = {"stages": stages, "examples": examples, "activity": activity, **out}
    response.output(dest, {k: v for k, v in output.items() if v})


if __name__ == "__main__":
    import sys

    reduce(*map(Path, sys.argv[1:]))
