"""Frozen diagnostic metadata for C2/D2. No EFIT, labels or shot ID in forward."""

import os
from pathlib import Path
from typing import NamedTuple

import m_batches as b
import torch

from tokop.cli.budget import atomic_json
from tokop.data.full import DATA, REPORT
from tokop.data.source import RAW, digest, store_digest

BASE = Path("artifacts/runs/cd2")
META = BASE / "diagnostics.json"
PUBLIC = Path("artifacts/m/CD2-inputs.json")
HEIGHT = {"ATM": 0.015, "AYC": 0.0145}


def diagnostic(attrs):
    r, t, n = (attrs[k] for k in ("major_radius", "t_e", "n_e"))
    kind = t["uda_name"].split("_")[0]
    if (
        kind not in HEIGHT
        or t["uda_name"] != kind + "_TE"
        or n["uda_name"] != kind + "_NE"
        or r["units"] != "m"
        or t["units"] != "eV"
        or n["units"] not in ("1 / m ** 3", "u * a")
    ):
        raise ValueError("Unexpected Thomson diagnostic or units")
    return [HEIGHT[kind], n["units"] == "1 / m ** 3"]


def build():
    path = DATA / "manifest.json"
    if digest(path) != b.read(REPORT / "audit.json")["manifest_sha256"]:
        raise ValueError("Changed membership")
    manifest = b.read(path)
    rows, counts = {}, {}
    for split, expected in (("train", 5641), ("val", 1357)):
        ids = manifest[split]
        for sid in ids:
            root = RAW / f"{sid}.zarr"
            if str(sid) in rows or store_digest(root) != manifest["store_sha256"][str(sid)]:
                raise ValueError("Changed diagnostic source")
            ts = root / "thomson_scattering"
            rows[str(sid)] = diagnostic(
                {k: b.read(ts / k / ".zattrs") for k in ("t_e", "n_e", "major_radius")}
            )
        if len(ids) != expected:
            raise ValueError("Changed cohort")
        counts[split] = {"shots": len(ids), "calibrated": sum(rows[str(s)][1] for s in ids)}
        print(split, counts[split], flush=True)
    BASE.mkdir(parents=True, exist_ok=True)
    if META.exists() and rows != b.read(META):
        raise ValueError("Keep prior metadata")
    atomic_json(META, rows)
    atomic_json(
        PUBLIC,
        {
            "diagnostics_sha256": digest(META),
            "manifest_sha256": digest(path),
            "code_sha256": digest(Path(__file__)),
            "counts": counts,
            "chord_z_m": HEIGHT,
        },
    )


class Inputs(NamedTuple):
    profiles: torch.Tensor
    sensors: torch.Tensor
    radii: torch.Tensor
    actuators: torch.Tensor
    times: torch.Tensor
    cut: torch.Tensor
    height: torch.Tensor
    calibrated: torch.Tensor

    def take(self, index):
        return Inputs(*(v[index] for v in self))

    def apply(self, masks):
        return Inputs(*masks.hide(self.profiles, self.sensors), *self[2:])


def attach(data, windows):
    cert = b.read(PUBLIC)
    if (
        digest(META) != cert["diagnostics_sha256"]
        or digest(Path(__file__)) != cert["code_sha256"]
        or digest(DATA / "manifest.json") != cert["manifest_sha256"]
    ):
        raise ValueError("Changed unit check")
    rows = b.read(META)
    for k, item in data.items():
        h, si = zip(*(rows[str(s)] for s in windows[k].shot_id), strict=True)
        device = item.inputs.profiles.device
        item.inputs = Inputs(
            *item.inputs, torch.tensor(h, device=device), torch.tensor(si, device=device)
        )


if __name__ == "__main__":
    os.umask(0o077)
    build()
