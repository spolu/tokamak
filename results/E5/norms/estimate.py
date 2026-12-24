"""Offline estimate for the matched XXL sweep. No cloud calls or admission side effects."""

import heapq
import math
from dataclasses import dataclass


@dataclass(frozen=True)
class Timing:
    targets_s: float  # Per two-rank training group
    predictions_s: float  # BF16 validation, all leads, per two-rank group
    save_s: float  # Per checkpoint, including readback

    def __post_init__(self):
        if not all(math.isfinite(x) and x > 0 for x in vars(self).values()):
            raise ValueError("Invalid timing")

    def releases(self):
        """Hours from admission. Include step zero, 20% validation margin and training scan."""
        monitor = 4800
        full = 12144 + 4 * 12096
        for i in range(1, 41):
            scans = (1 + i) * monitor + (i // 5) * full + (173963 if i == 40 else 0)
            seconds = i * (40000 / self.targets_s + self.save_s) + 1.2 * scans / self.predictions_s
            yield seconds / 3600


def estimate(groups, fps, *, helpers=False):
    """Model 120 complete panels. Assume even endpoints cost a full inference panel.

    The original admission model uses the slower FP32 probe, 90 s extra per
    panel and a two-hour allowance. The queue simulation also charges the wait
    for the first available checkpoint. In the hypothetical helper schedule,
    six GPUs can join only after all three groups finish. No training overlap
    on those GPUs. The allowance covers remaining terminal work and teardown;
    it does not cover setup or the probes, which precede admission.
    """
    if len(groups) != 3 or len(fps) != 2 or not all(math.isfinite(v) and v > 0 for v in fps):
        raise ValueError("Expected three pairs and two evaluator probes")
    releases = sorted(t for group in groups for t in group.releases())
    training = releases[-1]
    panel = (14240 / min(fps) + 90) / 3600
    slots = [0.0, 0.0] + ([training] * 6 if helpers else [])
    for t in releases:
        heapq.heapreplace(slots, max(t, slots[0]) + panel)
    return {
        "training_h": training,
        "panel_h": panel,
        "two_gpu_scoring_h": 60 * panel,
        "original_gate_h": max(training, 60 * panel) + 2,
        "queue_with_allowance_h": max(slots) + 2,
    }
