"""E1 direct H=1 scans: match origins within each comparison, not across them."""

import gc
from dataclasses import dataclass

import torch

from .fit import Schedule, train
from .matched import capacity_check
from .metrics import score_run
from .model import CONTEXTS, AxialT
from .panels import prepare, report

VALUES = (4, 8, 16, 32)
FRAMES = 200_000
FULL = (40_000, 100_000, 200_000)


@dataclass(frozen=True)
class Setting:
    axis: str
    value: int

    def __post_init__(self):
        if (
            self.axis not in ("context", "batch")
            or type(self.value) is not int
            or self.value not in (CONTEXTS if self.axis == "context" else VALUES)
        ):
            raise ValueError("Invalid scan setting")

    @property
    def history(self):
        return self.value if self.axis == "context" else 8

    @property
    def support_history(self):
        return 32 if self.axis == "context" else 8

    @property
    def batch(self):
        return self.value if self.axis == "batch" else 4

    @property
    def counts(self):
        # Ordered (train, validation); one contiguous trajectory per admitted run.
        extra = self.support_history - 8
        return {
            1: (26870 - 32 * extra, 12528 - 16 * extra),
            4: (26774 - 32 * extra, 12480 - 16 * extra),
        }

    def schedule(self):
        b = self.batch
        return Schedule(
            batch=b,
            updates=FRAMES // b,
            warmup=4000 // b,
            log_every=800 // b,
            recover_every=4000 // b,
            select_at=tuple(x // b for x in FULL),
        )


def launch(
    root, dest, revision, publish, guard, *, setting, factory=AxialT, plan=None, early_stop=None
):
    """One real optimizer batch per update. Never change batch size to recover from OOM."""
    if setting == Setting("batch", 4):
        raise ValueError("Reuse the verified direct H=1 control")
    if (
        torch.cuda.device_count() != 1
        or "H100" not in torch.cuda.get_device_name()
        or not torch.cuda.is_bf16_supported()
    ):
        raise RuntimeError("Need one BF16 H100")
    if plan is None:
        plan = setting.schedule()
    if plan.horizon != 1 or plan.batch != setting.batch:
        raise ValueError("Mismatched scan schedule")
    guard()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    print(setting, plan, torch.cuda.get_device_name(), torch.__version__, flush=True)
    training, valid, baselines = prepare(
        root,
        "cuda",
        history=setting.history,
        support_history=setting.support_history,
        sample_group=4,
    )
    for h, expected in setting.counts.items():
        if tuple(sum(map(len, p.support(h))) for p in (training, valid)) != expected:
            raise ValueError("Unexpected scan support")
    guard()
    print("verified panels and frozen transforms", setting.counts, flush=True)
    if setting.support_history != 8:
        # Keep the canonical E0 check, but publish persistence on the scan support.
        baselines = {"native_8": baselines}
        for panel in (training, valid):
            scores = []
            for run in panel.runs:
                guard()
                scores.append(score_run(run, panel.scales, history=setting.support_history))
            baselines[panel.name] = report(panel.runs, scores, persistence=True)
    guard()
    check = capacity_check(training, plan, guard, factory=factory)
    print("verified no-recompute training footprint", check, flush=True)
    gc.collect()
    torch.cuda.empty_cache()
    torch.manual_seed(plan.seed)
    return train(
        factory(history=setting.history).cuda(),
        training,
        valid,
        baselines | {"capacity": check},
        dest,
        revision,
        publish,
        guard,
        plan=plan,
        track_four=True,
        early_stop=early_stop,
    )
