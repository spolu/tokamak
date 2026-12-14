"""Create a private transfer archive. No raw stores, benchmark checkout, weights or Git history."""

import json
import os
import tarfile
from hashlib import file_digest
from pathlib import Path

ROOT = Path("artifacts/runs/full")
DATA = ROOT / "data"
AUDIT = Path("artifacts/full/audit.json")
TARGET = ROOT / "tokop-h100.tar"


def checksum(path):
    with path.open("rb") as file:
        return file_digest(file, "sha256").hexdigest()


def portable(info):
    info.uid = info.gid = info.mtime = 0
    info.uname = info.gname = ""
    if not info.isfile():
        raise ValueError(f"Expected regular file: {info.name}")
    return info


def bundle():
    audit = json.loads(AUDIT.read_text())
    hashes = {**audit["sha256"], "manifest.json": audit["manifest_sha256"]}
    if not set(hashes) <= {"train.npz", "val.npz", "manifest.json", "isolated.npz", "sustained.npz"}:
        raise ValueError("Unexpected data filename")
    for name, value in hashes.items():
        if checksum(DATA / name) != value:
            raise ValueError(f"Changed data: {name}")
    files = [
        AUDIT,
        Path("configs/h100.yaml"),
        Path("configs/pulses.yaml"),
        Path(".python-version"),
        Path("pyproject.toml"),
        Path("uv.lock"),
        Path("scripts/h100.sh"),
        Path("H100.md"),
        *Path("src/tokop").rglob("*.py"),
        *(DATA / k for k in hashes),
    ]
    temp = TARGET.with_suffix(".tmp")
    with tarfile.open(temp, mode="w") as archive:
        for path in sorted(files):
            archive.add(path, arcname=Path("tokop-h100") / path, recursive=False, filter=portable)
    temp.replace(TARGET)
    TARGET.chmod(0o600)
    sidecar = TARGET.with_suffix(".tar.sha256")
    sidecar.write_text(f"{checksum(TARGET)}  {TARGET.name}\n")
    print(f"Private bundle: {TARGET} ({TARGET.stat().st_size / 1e6:.1f} MB) and {sidecar}")


if __name__ == "__main__":
    os.umask(0o077)
    bundle()
