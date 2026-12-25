"""Frozen E4b XL 400k schedule and checkpoint identity, using the shared startup sampler."""

import gc
from functools import partial

import torch

from forecast import big, startup, training
from forecast.exports import cohort
from forecast.fit import train
from forecast.matched import capacity_check


class NullTraining(startup.StartupTraining):
    """Preserve the E4b sampler API and its historical optimizer loss."""

    def __init__(self, base):
        super().__init__(base, objective="mse")


draw = startup.draw
lengths = startup.lengths
PLAN = big.schedule(targets=big.DOUBLE_TARGETS)
POLICY = {"experiment": "E4b", **startup.policy(27094)}


def census(sizes):
    return startup.census(sizes, PLAN)


def identity(model, scales, *, revision, settings):
    return training.contract(
        model, scales, revision=revision, settings=settings | {"startup": POLICY}
    )


def launch(root, dest, revision, publish, guard):
    if (
        torch.cuda.device_count() != 1
        or "H100" not in torch.cuda.get_device_name()
        or not torch.cuda.is_bf16_supported()
    ):
        raise RuntimeError("Need one BF16 H100")
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    fit, valid, baseline = startup.prepare(root, "cuda", guard, objective="mse")
    for h, counts in big.REFERENCE.counts.items():
        if tuple(sum(map(len, p.support(h))) for p in (fit, valid)) != counts:
            raise ValueError("Changed matched score support")
    if (
        tuple(r.case for r in fit.base.runs) != tuple(cohort("train32"))
        or {"experiment": "E4b", **fit.policy} != POLICY
    ):
        raise ValueError("Changed training support")
    factory = partial(big.build, "xl")
    baseline["capacity"] = capacity_check(fit, PLAN, guard, factory=factory)
    print("E4b support verified", POLICY, flush=True)
    gc.collect()
    torch.cuda.empty_cache()
    torch.manual_seed(PLAN.seed)
    return train(
        factory(history=4).cuda(),
        fit,
        valid,
        baseline,
        dest,
        revision,
        publish,
        guard,
        plan=PLAN,
        track_four=True,
        early_stop=big.STOP,
        identity_factory=identity,
    )
