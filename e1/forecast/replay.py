"""Retrospective +8 µs evaluation of immutable H=1 snapshots. No training or selection."""

from dataclasses import dataclass

import torch

from .data import load
from .exports import cohort, digest
from .h4 import PARENT_REVISION
from .model import AxialT
from .panels import SCALE_PIN, Panel, frozen
from .training import contract

STEPS = tuple(range(500, 25_001, 500))
FULL = (1000, 5000, 10000, 15000, 20000, 25000)


@dataclass
class Replay:
    model: torch.nn.Module
    training: Panel
    validation: Panel

    @classmethod
    def prepare(cls, root, device):
        train = [load(root, case) for case in cohort("train32")]
        scales = frozen(train)
        valid = [load(root, case) for case in cohort("validation")]
        left = Panel(train, "train32", scales, device)
        right = Panel(valid, "validation", scales, device)
        if tuple(sum(map(len, p.four)) for p in (left, right)) != (26774, 12480):
            raise ValueError("Four-step support changed")
        return cls(AxialT().to(device), left, right)

    def restore(self, path, sha256, step):
        if step not in STEPS or digest(path) != sha256:
            raise ValueError("Invalid snapshot or checksum")
        state = torch.load(path, weights_only=True, map_location="cpu")
        settings = state["identity"]["settings"]
        expected = contract(
            self.model, self.training.scales, revision=PARENT_REVISION, settings=settings
        )
        if (
            state["step"] != step
            or state["identity"] != expected
            or settings["horizon"] != 1
            or settings["batch"] != 4
            or settings["scales"] != SCALE_PIN
            or tuple(settings["select_at"]) != FULL
            or settings["validation_markers"] != [r.marker_sha256 for r in self.validation.runs]
        ):
            raise ValueError("Wrong step, model, input or transform")
        self.model.load_state_dict(state["model"], strict=True)

    def measure(self, step, *, full, bf16=True):
        """Keep all four leads for audit. The plotted metric is lead_mse[3], not mse."""
        if step not in (FULL if full else STEPS):
            raise ValueError("Unexpected checkpoint for this support")
        panels = {"valid": self.validation}
        if not full:
            panels["train"] = self.training
        return {
            k: p.four_scores(self.model, full=full, batch=8, bf16=bf16) for k, p in panels.items()
        }
