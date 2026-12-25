"""Join verified terminal XXL comparisons. No checkpoint selection or inference."""

import argparse
from pathlib import Path

from results.E5 import endpoints
from results.E5.norms.curves import CONTROL, STYLES

# Use the original reference tables, not a control estimated from any new fit.
TABLES = {
    "summary": (endpoints.DEST, ("window",)),
    "radial-summary": (endpoints.DEST, ("window", "metric")),
    "separatrix": (endpoints.DEST, ("window", "run")),
    "correction": (endpoints.DEST, ("run",)),
    "violations": (endpoints.SHORT, ("window", "run", "field")),
    "screen": (endpoints.SHORT, ()),
    "power": (endpoints.SHORT, ("site", "metric")),
}


def rows(source, table):
    for r in endpoints.load(source, table):
        if table != "power" or (r["group"] == "all" and r["train_p90_abs_log"]):
            yield r


def reference(table):
    return [r for r in rows(TABLES[table][0], table) if r["model"] in (CONTROL, "Gkeyll")]


def paired(source, table, model):
    """Reject changed control values and missing, duplicate or unpaired observations."""
    ref = reference(table)
    data = list(rows(source, table))
    if [r for r in data if r["model"] != model] != ref:
        raise ValueError(f"Changed control: {table}")
    new = [r for r in data if r["model"] == model]
    keys = TABLES[table][1]
    expected = {tuple(r[k] for k in keys) for r in ref if r["model"] == CONTROL}
    if len(new) != len(expected) or {tuple(r[k] for k in keys) for r in new} != expected:
        raise ValueError(f"Unmatched support: {table}")
    return new


def shaping(source, tag):
    """Compare signs on each pair's shared support. No median on incomplete data."""
    expected = {(r["window"], r["metric"]) for r in reference("radial-summary")}
    for r in endpoints.load(source, "contrast-errors"):
        if (r["site"], r["kappa"]) != ("pooled", "both"):
            continue
        key = r["window"], r["metric"]
        support, resolved = int(r["support"]), int(r["resolved"])
        if key not in expected or int(r["total"]) != 24 or not 0 <= resolved <= support <= 24:
            raise ValueError("Invalid shaping comparison")
        expected.remove(key)
        result = {
            "model": tag,
            "window": key[0],
            "metric": key[1],
            "total": 24,
            "support": support,
            "resolved": resolved,
        }
        for name, prefix in (("xxl", "control_"), (tag, "")):
            sign, strong = (int(r[f"{name}_{k}"]) for k in ("sign", "resolved_sign"))
            if not (0 <= strong <= resolved and 0 <= sign - strong <= support - resolved):
                raise ValueError("Invalid contrast sign counts")
            result[prefix + "sign"] = sign
            result[prefix + "resolved_sign"] = strong
            result[prefix + "error_median"] = r[name + "_error_median"] if support == 24 else None
        yield result
    if expected:
        raise ValueError("Missing shaping comparisons")


def export(sources, dest):
    """Accept only completed loss pairs. Never duplicate the MSE or Gkeyll reference."""
    by_model = {}
    for source in sources:
        (model,) = [r["model"] for r in endpoints.load(source, "screen") if r["model"] != CONTROL]
        if model not in STYLES or model == "mse" or model in by_model:
            raise ValueError("Unknown or duplicate norm")
        by_model[model] = source
    if not by_model:
        raise ValueError("No completed comparisons")
    result = {table: reference(table) for table in TABLES}
    result["shaping"] = []
    for name in STYLES:
        if name not in by_model:
            continue
        source = by_model[name]
        for table in TABLES:
            result[table].extend(paired(source, table, name))
        result["shaping"].extend(shaping(source, name))
    dest.mkdir(exist_ok=False, parents=True)
    for table, records in result.items():
        endpoints.write(dest / f"{table}.csv", records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", type=Path, nargs="+", required=True)
    parser.add_argument("--dest", type=Path, required=True)
    export(**vars(parser.parse_args()))
