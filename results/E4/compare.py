"""E4-B vs E2d XL 400k: paired forecast comparisons on the original nine fields."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from forecast import data, moment13
from forecast.exports import cohort, digest

HERE = Path(__file__).parent / "live"
CONTROL = "6f233e6f9b7782093b96d30be855901f4a4c9b13b960078e1d8974e7ad0017b9"
REVISION = "f77c3ec4844c42a188674b18f1dfb8421eef8c9c"
METRICS = ("valid_loss", "valid_h4_loss", "valid_lead_4")


def read(path):
    return json.loads(path.read_bytes())


def control_file(root, key):
    marker = root / "complete.json"
    if digest(marker) != CONTROL:
        raise ValueError("Wrong 400k control")
    path = root / "evidence" / key
    if digest(path) != read(marker)["files"][key]["sha256"]:
        raise ValueError("Control digest mismatch")
    return read(path)


def match(control, new):
    for key in ("inputs", "history", "split", "static", "controls", "panel", "model", "settings"):
        if control[key] != new[key]:
            raise ValueError("Unmatched experiment: " + key)
    if (
        new["revision"] != REVISION
        or tuple(new["field_order"]) != moment13.FIELDS
        or new["selection_fields"] != control["field_order"]
        or tuple(control["field_order"]) != data.FIELDS
        or new["m3_units"] != moment13.UNITS
    ):
        raise ValueError("Invalid E4-B input contract")
    for key, transform in control["transforms"].items():
        for attr, values in transform.items():
            other = new["transforms"][key][attr]
            if key == "fields":
                if len(other) != 13:
                    raise ValueError("Missing M3 transforms")
                other = other[:9]
            if other != values:
                raise ValueError("Unmatched shared transform")


def full(record):
    ids = [c.sid for c in cohort("validation")]
    reset = record["validation"]
    free = record["rollout"]["valid"]
    if reset["targets"] != 12144 or free["origins"] != 12096 or reset["by_run"].keys() != set(ids):
        raise ValueError("Unmatched evaluation origins")
    a = np.array([reset["by_run"][i]["mse"] for i in ids])
    b = np.array(free["by_run"])
    if a.shape != (16, 9) or b.shape != (16, 4, 9):
        raise ValueError("Only the common nine fields enter the comparison")
    scores = np.stack([a, b.mean(axis=1), b[:, -1]])
    if not np.isfinite(scores).all() or (scores < 0).any():
        raise ValueError("Invalid validation error")
    np.testing.assert_allclose(
        scores.mean(axis=(1, 2)), [record["curve"][k] for k in METRICS], rtol=1e-12
    )
    return scores


def paired(old, new):
    if old["curve"]["scope"] != "full" or new["curve"]["scope"] != "full":
        raise ValueError("Compare only full scores")
    if old["curve"]["step"] != new["curve"]["step"]:
        raise ValueError("Unmatched step")
    left, right = full(old), full(new)
    cases = cohort("validation")
    for group in ("all", *sorted({c.group for c in cases})):
        ids = [i for i, c in enumerate(cases) if group == "all" or c.group == group]
        for k, metric in enumerate(METRICS):
            x, y = left[k, ids], right[k, ids]
            for i, field in enumerate((*data.FIELDS, "mean9")):
                a, b = (s[:, i] if i < 9 else s.mean(axis=1) for s in (x, y))
                yield {
                    "targets": new["curve"]["examples"],
                    "group": group,
                    "metric": metric,
                    "field": field,
                    "runs": len(ids),
                    "lower_with_13": int((b < a).sum()),
                    "moment9": a.mean(),
                    "moment13_common": b.mean(),
                    "delta": (b - a).mean(),
                    "reduction_pct": 100 * (1 - b.mean() / a.mean()) if a.mean() > 0 else None,
                }


def by_run(old, new):
    """Match common nine-field means by run; never pool the four extra fields with them."""
    left, right = full(old).mean(axis=2), full(new).mean(axis=2)
    reset, free = new["validation"]["m3"], new["rollout"]["valid"]["m3"]
    a, b = np.asarray(reset["by_run"]), np.asarray(free["by_run"])
    if a.shape != (16, 4) or b.shape != (16, 4, 4):
        raise ValueError("Incomplete M3 support")
    if any(not np.isfinite(x).all() or (x < 0).any() for x in (a, b)):
        raise ValueError("Invalid M3 scores")
    np.testing.assert_allclose(a.mean(axis=0), [reset["fields"][f] for f in moment13.M3])
    np.testing.assert_allclose(b.mean(axis=(0, 2)), free["lead_mse"])
    np.testing.assert_allclose([a.mean(), b.mean()], [reset["mse"], free["mse"]])
    for k, extra in enumerate((a, b.mean(axis=1), b[:, -1])):
        for j, case in enumerate(cohort("validation")):
            yield {
                "targets": new["curve"]["examples"],
                "run": case.sid,
                "group": case.group,
                "metric": METRICS[k],
                "moment9": left[k, j],
                "moment13_common": right[k, j],
                **dict(zip(moment13.M3, extra[j], strict=True)),
            }


def rows(control, job, *, complete, run_table=None):
    folder = job / "evidence"
    match(control_file(control, "identity.json"), read(folder / "identity.json"))
    marker = read(job / "complete.json") if complete else None
    plan = moment13.PLAN
    if complete and (
        marker["revision"] != REVISION
        or marker["status"] != "complete"
        or marker["steps"] != plan.updates
        or digest(folder / "identity.json") != marker["files"]["identity.json"]["sha256"]
    ):
        raise ValueError("Wrong or incomplete endpoint")
    history, details = [], []
    for step in range(0, plan.updates + 1, plan.recover_every):
        for scope in ("monitor", "scores") if step in plan.select_at else ("monitor",):
            k = f"{scope}/{step:05d}.json"
            if not (folder / k).is_file() and not complete:
                return history, details
            a, b = control_file(control, k), read(folder / k)
            if marker is not None:
                if digest(folder / k) != marker["files"][k]["sha256"]:
                    raise ValueError("Changed matched score")
                if (
                    step
                    and b["checkpoint_sha256"] != marker["files"][f"recover/{step:05d}.pt"]["sha256"]
                ):
                    raise ValueError("Recovery digest mismatch")
            c, d = a["curve"], b["curve"]
            if d["step"] != step or any(
                c[key] != d[key] for key in ("scope", "step", "examples", "lr")
            ):
                raise ValueError("Unmatched learning curve")
            if scope == "scores":
                if complete:
                    audits = [read(root / f"audit-{step}.json") for root in (control, job)]
                    for receipt, score in zip(audits, (a, b), strict=True):
                        if receipt["digest"] != score["checkpoint_sha256"]:
                            raise ValueError("Wrong audited checkpoint")
                    if audits[0]["sampler_sha"] != audits[1]["sampler_sha"]:
                        raise ValueError("Unmatched sampler")
                details.extend(paired(a, b))
                if run_table is not None:
                    run_table.extend(by_run(a, b))
            history.append(
                {
                    "targets": d["examples"],
                    "scope": d["scope"],
                    **{
                        f"{model}_{key}": curve[key]
                        for model, curve in (("moment9", c), ("moment13_common", d))
                        for key in ("train_loss", *METRICS, "training_s")
                    },
                    "m3_reset": b.get("validation", {}).get("m3", {}).get("mse"),
                    "m3_h4": b["rollout"]["valid"]["m3"]["mse"],
                    "m3_lead4": b["rollout"]["valid"]["m3"]["lead_mse"][-1],
                }
            )
    return history, details


def export(control, job, dest, *, complete=True):
    cases = []
    history, details = rows(control, job, complete=complete, run_table=cases)
    if not history:
        raise ValueError("No matched monitor point yet")
    if not complete and dest.resolve() == HERE.resolve():
        raise ValueError("Write live snapshots to a separate private folder")
    dest.mkdir(parents=True, exist_ok=True)
    for name, table in [("curves", history), ("paired", details), ("runs", cases)]:
        if table:
            with (dest / (name + ".csv")).open("w", newline="") as stream:
                w = csv.DictWriter(stream, fieldnames=table[0], lineterminator="\n")
                w.writeheader()
                w.writerows(table)
    print(json.dumps(history[-1], allow_nan=False))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("control", type=Path)
    cli.add_argument("job", type=Path)
    cli.add_argument("--dest", type=Path, default=HERE)
    cli.add_argument("--live", dest="complete", action="store_false")
    export(**vars(cli.parse_args()))
