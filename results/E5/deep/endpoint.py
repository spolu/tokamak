"""Reduce one verified deep replay and join the three archived E5 controls, without inference."""

import argparse
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

from forecast import exports

from results.E5 import endpoints
from results.E5.deep.compare import DEEP, DESIGNS, XL, C
from results.E5.norms import terminal

HERE = Path(__file__).parent
NORMS = HERE.parent / "norms/physics"
# Seven tables from results/E5/batch/physics at 7a7d2fa0f976ec27181157229bc8cb374f22004f.
BATCH_PIN = "f101faa8ea8e6793df2113cecef43d2a3f56f7aa695aa376ba1ba6056145c84b"
LABELS = {terminal.CONTROL: "XXL MSE", C: "XXL B4", XL: "XL B8", DEEP: "Deep B8"}


def verify(source, ledger):
    report = endpoints.read(ledger)
    if report["status"] != "complete" or report["revision"] != DESIGNS[DEEP][0]:
        raise ValueError("Wrong deep production ledger")
    files = report["artifacts"]
    for key in (
        "panel/draws.json",
        "panel/calibration.json",
        "panel/persistence.json",
        "panel/scales.json",
        f"{DEEP}/identity.json",
        f"{DEEP}/selection.json",
        f"{DEEP}/terminal_train.json",
        f"{DEEP}/physics.json",
    ):
        exports.verify_file(source / key, files[key])
    run = source / DEEP
    identity = endpoints.read(run / "identity.json")
    selection = endpoints.read(run / "selection.json")
    end = selection["terminal"]
    step = end["step"]
    if (
        identity["revision"] != report["revision"]
        or identity["settings"]["objective"] != "relative"
        or identity["settings"]["batch"] != 8
        or identity["model"]["depth"] != 12
        or end["examples"] != step * 8
        or files[f"{DEEP}/recover/{step:06}.pt"]["sha256"] != end["checkpoint_sha256"]
        or selection["draws"] != endpoints.read(source / "panel/draws.json")[DEEP][str(step)]
    ):
        raise ValueError("Wrong deep terminal checkpoint or training stream")
    for name in ("scores", "physics", "metrics"):
        for path in (run / name).iterdir():
            exports.verify_file(path, files[path.relative_to(source).as_posix()])


def controls(batch, table):
    """Use published baseline scores only on exactly the same run/window/metric support."""
    ref = terminal.reference(table)
    columns = terminal.TABLES[table][1]

    def keys(rows):
        return [tuple(r[k] for k in columns) for r in rows]

    expected = keys(r for r in ref if r["model"] == terminal.CONTROL)
    if not expected or len(set(expected)) != len(expected):
        raise ValueError(f"Invalid reference support: {table}")
    for path, model in ((NORMS, C), (batch, XL)):
        rows = list(terminal.rows(path, table))
        if [r for r in rows if r["model"] == "Gkeyll"] != [r for r in ref if r["model"] == "Gkeyll"]:
            raise ValueError(f"Changed Gkeyll reference: {table}")
        selected = [r for r in rows if r["model"] == model]
        if sorted(keys(selected)) != sorted(expected):
            raise ValueError(f"Unmatched {model} support: {table}")
        ref.extend(selected)
    return ref


def check_batch(batch):
    h = hashlib.sha256()
    for name in sorted(terminal.TABLES):
        h.update((name + "\n").encode())
        h.update((batch / f"{name}.csv").read_bytes())
    if h.hexdigest() != BATCH_PIN:
        raise ValueError("Changed XL B8 reference tables")


def export(source, reference, fields, receipts, ledger, batch, dest):
    verify(source, ledger)
    check_batch(batch)
    with TemporaryDirectory() as work:
        pair = Path(work)
        endpoints.xxl_pair(source, reference, fields, receipts, ledger, pair, alternative=DEEP)
        tables = {
            name: controls(batch, name) + terminal.paired(pair, name, DEEP) for name in terminal.TABLES
        }
        # Shaping must use the common support of the actual pair, not other models' medians.
        tables["shaping"] = list(terminal.shaping(pair, "deep"))
        for name in ("cold-validity", "holes", "hole-errors", "profile-scores", "contrast-errors"):
            tables[name] = endpoints.load(pair, name)
    dest.mkdir(exist_ok=False, parents=True)
    for name, rows in tables.items():
        endpoints.write(dest / f"{name}.csv", rows)


def plot(dest):
    terminal.plot(dest, names=LABELS, heading="E5 · Turbulent particle flux at the separatrix")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--source", nargs=6, type=Path, metavar=("DEEP", "MSE", "WARM", "RECEIPTS", "LEDGER", "BATCH")
    )
    cli.add_argument("--dest", type=Path, default=HERE / "physics")
    args = cli.parse_args()
    if args.source:
        export(*args.source, args.dest)
    plot(args.dest)
