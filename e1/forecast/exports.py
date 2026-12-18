"""Read-only E1 input contract. No bucket enumeration, credentials or archive access."""

import hashlib
import json
import os
import re
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from tempfile import NamedTemporaryFile

PIN = "b4143ea96c5e437f22a1174d61c610075f89c7414fd0f8efe621e3e1bbdcae2f"
SPLIT = Path(__file__).resolve().parents[2] / "Gkeyll TCV run splits.json"
MARKER = "_verified.json"
INPUTS = (
    "core/index.json",
    "extended/index.json",
    "core/geometry.npz",
    "core/fields.npy",
    "extended/fields.npy",
)
REFERENCE = "reference.npz"  # Optional for independent scoring checks; never a model input.
MAX_MARKER = 1 << 20


@dataclass(frozen=True)
class Case:
    sid: str
    role: str
    group: str
    kappa: float
    delta: float
    power: float
    first: int

    @property
    def prefix(self):
        return f"v1/{'train' if self.role == 'fit' else 'validation'}/{self.sid}/"


@cache
def cohort(name):
    """Derive the only admissible cases from the frozen geometry panel, not the power panel."""
    raw = SPLIT.read_bytes()
    if hashlib.sha256(raw).hexdigest() != PIN:
        raise ValueError("Split manifest changed")
    if name not in ("pilot", "train32", "validation"):
        raise ValueError("Unsupported cohort")
    cases = []
    for r in json.loads(raw)["runs"]:
        first = r["geometry_first_train_size"]
        if name == "validation":
            admitted = r["geometry_role"] == "select" and first == 0
        else:
            admitted = r["geometry_role"] == "fit" and first in (
                (8,) if name == "pilot" else (8, 32)
            )
        if admitted:
            cases.append(
                Case(
                    r["id"],
                    r["geometry_role"],
                    r["shape_block"],
                    r["kappa"],
                    r["delta"],
                    r["power_MW"],
                    first,
                )
            )
    expected = {"pilot": 8, "train32": 32, "validation": 16}[name]
    if len(cases) != expected or len({c.sid for c in cases}) != expected:
        raise ValueError("Unexpected cohort size")
    return tuple(cases)


def admit(case):
    if case not in cohort("train32") and case not in cohort("validation"):
        raise ValueError("Run or role outside the E1 roster")


def digest(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError("Expected regular file")
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def manifest(raw, case, *, reference=False):
    admit(case)
    if len(raw) > MAX_MARKER:
        raise ValueError("Oversized marker")
    m = json.loads(raw)
    if (
        m["schema"] != 1
        or m["id"] != case.sid
        or m["role"] != case.role
        or m["source_manifest"] != PIN
        or not re.fullmatch("[0-9a-f]{40}", m["recipe"])
        or not re.fullmatch("[0-9a-f]{64}", m["source_sha256"])
    ):
        raise ValueError("Wrong marker identity")
    names = INPUTS + ((REFERENCE,) if reference else ())
    for key in names:
        obj = m["objects"].get(key, {})
        if (
            not isinstance(obj.get("bytes"), int)
            or not 0 < obj["bytes"] <= 4_000_000_000
            or not re.fullmatch("[0-9a-f]{64}", obj.get("sha256", ""))
            or not re.fullmatch(r'"[0-9a-f]{32}(-[0-9]+)?"', obj.get("etag", ""))
        ):
            raise ValueError("Bad or missing object: " + key)
    return {k: m["objects"][k] for k in names}


def verify_file(path, obj):
    if path.stat().st_size != obj["bytes"] or digest(path) != obj["sha256"]:
        raise ValueError("Export checksum mismatch: " + path.name)


def verify(root, case, *, reference=False):
    """Also check the staged files on a fresh process, before memory mapping."""
    admit(case)
    folder = root / case.prefix
    marker = folder / MARKER
    if marker.is_symlink() or marker.stat().st_size > MAX_MARKER:
        raise ValueError("Bad marker")
    content = marker.read_bytes()
    for name, obj in manifest(content, case, reference=reference).items():
        verify_file(folder / name, obj)
    return hashlib.sha256(content).hexdigest()


def install(path, chunks, meta):
    """Publish only complete, verified files. A conflict never replaces an existing input."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent) as tmp:
        h = hashlib.sha256()
        for block in chunks:
            if tmp.tell() + len(block) > meta["bytes"]:
                raise ValueError("Oversized download")
            h.update(block)
            tmp.write(block)
        if tmp.tell() != meta["bytes"] or h.hexdigest() != meta["sha256"]:
            raise ValueError("Download checksum mismatch")
        tmp.flush()
        os.fsync(tmp.fileno())
        os.link(tmp.name, path)


def stage(get, root, case, *, reference=False):
    """get(relative_key, **kwargs) is a GET-only transport bound to the private export bucket."""
    admit(case)
    folder = root / case.prefix
    response = get(case.prefix + MARKER)
    with response["Body"] as stream:
        raw = stream.read(MAX_MARKER + 1)
    if (
        len(raw) != response["ContentLength"]
        or hashlib.sha256(raw).hexdigest() != response["Metadata"]["sha256"]
    ):
        raise ValueError("Invalid marker checksum")
    objects = manifest(raw, case, reference=reference)
    marker = folder / MARKER
    if marker.exists() and marker.read_bytes() != raw:
        raise ValueError("Pinned export changed")
    for key, obj in objects.items():
        path = folder / key
        if path.exists():
            verify_file(path, obj)
            continue
        r = get(case.prefix + key, IfMatch=obj["etag"])
        with r["Body"] as stream:
            if (
                r["ContentLength"] != obj["bytes"]
                or r["ETag"] != obj["etag"]
                or r.get("ContentEncoding", "identity") != "identity"
            ):
                raise ValueError("Response version, size or encoding changed")
            install(path, iter(lambda: stream.read(4 << 20), b""), obj)
    if not marker.exists():
        install(marker, [raw], {"bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()})
    return sum(obj["bytes"] for obj in objects.values())
