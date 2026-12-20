"""Read only E0's train32/validation receipts and the 14 selected E2 endpoints."""

import json
from dataclasses import dataclass

import numpy as np
import torch
from e0 import reference

from forecast import big, comparison, data, training
from forecast.exports import MARKER, PIN, REFERENCE, SPLIT, cohort, digest, manifest, verify_file
from forecast.model import AxialT
from forecast.panels import SCALE_FILE, SCALE_PIN
from forecast.stats import Scales, Transform, population

MANIFEST = SPLIT.parent / "results/E2/checkpoints.json"
PANEL_PIN = "7fa41543ace5ba3b88054443bbff4c3cbd91b4ad2c6fa3020bd921395c6ea2ef"
STEPS = reference.WINDOW
HISTORY = 4
SUPPORT = 32


def endpoints():
    if digest(MANIFEST) != PANEL_PIN:
        raise ValueError("Changed E2 panel")
    return json.loads(MANIFEST.read_bytes())["checkpoints"]


def origin(frame, time_s, revision):
    """Last row of A, not the first row of B. Never move a broken window."""
    reference.last_pair(frame, time_s)
    reference.reference_revision(revision, frame)
    index = len(frame) - STEPS - 1
    if index not in data.origins(frame, STEPS, history=SUPPORT):
        raise ValueError("Missing origin support")
    return index


@dataclass(frozen=True)
class Panel:
    scales: Scales
    validation: tuple
    # Training cutouts only. Validation references never enter calibration.
    training: dict

    def load(self, root, case):
        """Rehash both field payloads before inference, even on a previously staged host."""
        index = cohort("validation").index(case)
        run = data.load(root, case)
        if run.marker_sha256 != self.validation[index]:
            raise ValueError("Wrong validation export")
        origin(run.frame, run.time_s, run.revision)
        return run


def inspect(root, case):
    folder = root / case.prefix
    path = folder / MARKER
    marker = digest(path)
    objects = manifest(path.read_bytes(), case, reference=True)
    for name in ("core/index.json", "extended/index.json", "core/geometry.npz", REFERENCE):
        verify_file(folder / name, objects[name])
    a, b = (json.loads((folder / k / "index.json").read_bytes()) for k in ("core", "extended"))
    data.columns(a, b)
    frame, time_s, revision = data.clock(a, b)
    origin(frame, time_s, revision)
    controls = np.array([case.kappa, case.delta, case.power], dtype=float)
    if a["controls"] != dict(zip(data.CONTROLS, controls, strict=True)):
        raise ValueError("Control mismatch")
    geo = data.geometry(folder / "core/geometry.npz")
    with np.load(folder / "core/geometry.npz", allow_pickle=False) as g:
        ix, iz = reference.midplane(g["x"], g["z"])
    with np.load(folder / REFERENCE, allow_pickle=False) as z:
        if (
            str(z["id"]) != case.sid
            or str(z["manifest"]) != PIN
            or str(z["reference_revision"]) != revision[-1]
            or tuple(z["moment9_fields"]) != data.FIELDS
            or not np.array_equal(z["frame"], frame[-2 * STEPS :])
            or not np.array_equal(z["time_s"], time_s[-2 * STEPS :])
            or not np.array_equal(z["ix"], ix)
            or int(z["iz"]) != iz
            or int(z["m9_cell_count"]) != len(frame) * np.prod(data.GRID)
        ):
            raise ValueError("Unmatched physical reference")
        row = {k: z[k] for k in z.files} if case.role == "fit" else None
    return marker, geo, controls, row, len(frame)


def prepare(root):
    """Rebuild the training contract from small verified files, not a second 90 GB copy."""
    if digest(SCALE_FILE) != SCALE_PIN:
        raise ValueError("Changed E0 calibration")
    frozen = json.loads(SCALE_FILE.read_bytes())
    ref = frozen["moment9"]
    train = cohort("train32")
    if frozen["training_ids"] != [c.sid for c in train] or tuple(ref["fields"]) != data.FIELDS:
        raise ValueError("Changed training order")
    rows = [inspect(root, c) for c in train]
    training_rows = {c.sid: row[3] for c, row in zip(train, rows, strict=True)}
    count = sum(r["m9_cell_count"] for r in training_rows.values())
    if count != ref["cell_count"]:
        raise ValueError("Changed train32 support")
    mean = sum(r["m9_total"] for r in training_rows.values()) / count
    std = np.sqrt(sum(r["m9_squares"] for r in training_rows.values()) / count - mean**2)
    np.testing.assert_allclose((mean - ref["mean"]) / std, 0, atol=1e-10)
    np.testing.assert_allclose(std, ref["std"], rtol=1e-10)
    scales = Scales(
        "train32",
        tuple(r[0] for r in rows),
        Transform(np.array(ref["mean"]), np.array(ref["std"]), np.zeros(9, dtype=bool)),
        population((r[1] for r in rows), allow_constant=True),
        population((r[2][:, None] for r in rows), allow_constant=True),
    )
    validation = [inspect(root, c) for c in cohort("validation")]
    if sum(r[4] for r in validation) != 12656:
        raise ValueError("Changed validation support")
    return Panel(scales, tuple(r[0] for r in validation), training_rows)


def restore(weights, name, panel):
    entry = endpoints()[name]
    path = weights / (name + ".pt")
    verify_file(path, entry)
    state = torch.load(path, weights_only=True, map_location="cpu")
    job = entry["job"]
    if job == "reference":
        model = AxialT(history=HISTORY)
    elif entry["targets"] == 200_000:
        model = comparison.build(job)
    else:
        model = big.build(job)
    identity = state["identity"]
    cfg = identity["settings"]
    expected = training.contract(model, panel.scales, revision=entry["revision"], settings=cfg)
    if (
        identity != expected
        or tuple(cfg["validation_markers"]) != panel.validation
        or cfg["scales"] != SCALE_PIN
        or (cfg["seed"], cfg["batch"], cfg["horizon"], cfg["support_history"])
        != (17, 4, 1, SUPPORT)
        or not state["step"] == entry["step"] == cfg["updates"] == entry["targets"] // 4
        or sum(x.numel() for x in model.parameters()) != entry["parameters"]
    ):
        raise ValueError("Endpoint, input, transform or architecture mismatch")
    model.load_state_dict(state["model"], strict=True)
    if not all(torch.isfinite(x).all() for x in model.state_dict().values()):
        raise ValueError("Nonfinite weights")
    model.endpoint = name, entry["sha256"]
    return model.eval()
