"""Keep only the Deep XL MSE rows needed from the two-loss terminal reduction."""

import argparse
import csv
import hashlib
from pathlib import Path

HERE = Path(__file__).parent
# E5 Deep XL, revision 88ea1e109aaa23e9b815e35cc059136cb5be11b4, endpoint.py outputs.
PINS = {
    "holes.csv": "f57bd14bb77a3e3d64472d32a362ab4b122c0d72eb52c1186604b59cad8ff841",
    "profiles.csv": "0d4fdc7332eea2c630c781068f33c51737c9a39752291ed6f3103fa5a66b080b",
}


def export(source, dest):
    tables = {}
    for name, pin in PINS.items():
        path = source / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != pin:
            raise ValueError(f"Not the verified Deep XL terminal reduction: {name}")
        with path.open() as stream:
            if name == "holes.csv":
                tables[name] = [
                    r
                    for r in csv.DictReader(stream)
                    if r["model"] == "dxl-mse" and r["window"] in ("warm", "tail")
                ]
            else:
                tables[name] = [
                    {k: v for k, v in r.items() if not k.startswith("relative")}
                    for r in csv.DictReader(stream)
                    if r["window"] == "warm"
                    and r["run"] in ("00252", "00254")
                    and r["metric"] == "Ti"
                    and 5 <= int(r["cell"]) <= 23
                ]
    if len(tables["holes.csv"]) != 16 * 2 * 4 or len(tables["profiles.csv"]) != 2 * 19:
        raise ValueError("Incomplete Deep XL observations")
    dest.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        with (dest / name).open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=table[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(table)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("--dest", type=Path, default=HERE / "deep")
    export(**vars(cli.parse_args()))
