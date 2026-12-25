"""E5 loss ablation. Bind a single training objective in a dedicated E5 torchrun process."""

import sys
from functools import partial
from types import SimpleNamespace

import torch

from forecast import e5 as reference

RUNS = {name: ("xxl", 1_600_000) for name in ("rmse", "mae", "relative")}
# The original multi-pair grid stays frozen. D can run only as a standalone pair.
PAIR_RUNS = {**RUNS, "weighted": ("xxl", 1_600_000)}
DEVICES = {"rmse": (0, 1), "mae": (2, 3), "relative": (4, 5)}
EVALUATORS = (6, 7)
PARAMETERS = reference.PARAMETERS
STOP = reference.STOP
EPS = 1e-6


def schedule(run):
    if run not in PAIR_RUNS:
        raise ValueError("Unknown loss")
    return reference.schedule("xxl-1.6m")


def rank_slice(run, rank):
    if run not in PAIR_RUNS or type(rank) is not int or rank not in (0, 1):
        raise ValueError("Expected one of two training ranks")
    return slice(2 * rank, 2 * rank + 2)


def build(size):
    if size != "xxl":
        raise ValueError("Only the E5 XXL architecture")
    return reference.build(size)


def objective(name, prediction, target):
    """Standardized FP32, spatial reduction first and equal example/channel weights."""
    if prediction.shape != target.shape or target.ndim != 5 or target.shape[1] != 9:
        raise ValueError("Expected matching [batch,9,x,y,z] fields")
    y = target.float()
    error = prediction.float() - y
    if name == "mae":
        return error.abs().mean()
    spatial = (-3, -2, -1)
    if name == "rmse":
        return (error.square().mean(dim=spatial) + EPS**2).sqrt().mean()
    if name == "relative":
        num = torch.linalg.vector_norm(error, dim=spatial)
        den = torch.linalg.vector_norm(y, dim=spatial)
        return (num / (den + EPS)).mean()
    if name == "weighted":
        # Same stabilized target RMS as C; square the residual, not the weight.
        cells = y.shape[2] * y.shape[3] * y.shape[4]
        scale = (torch.linalg.vector_norm(y, dim=spatial) + EPS) / cells**0.5
        return (error.square().mean(dim=spatial) / scale).mean()
    raise ValueError("Unknown loss")


def one_step(name, model, history, geometry, controls, targets, *, recompute=False):
    if (
        recompute
        or history.ndim != 6
        or history.shape[1] != 4
        or targets.shape != history[:, :1].shape
    ):
        raise ValueError("Expected four real/padded slots and one target without recomputation")
    return objective(name, model(history, geometry, controls), targets[:, 0])


def _bind(run, config):
    """One group per interpreter. Keep evaluation and the archived E5 sources untouched."""
    from forecast import e5_probe, e5_run, model, training

    if run not in config.RUNS or any(module.e5 is not reference for module in (e5_probe, e5_run)):
        raise ValueError("Unexpected run or already bound")
    # The probe uses both its own parity call and training.update. Production uses
    # e5_run.update. All three must differentiate the same local batch mean.
    callers = (e5_probe, training, e5_run)
    if any(module.rollout_loss is not model.rollout_loss for module in callers):
        raise ValueError("Unexpected training objective")
    e5_probe.e5 = e5_run.e5 = config
    loss = partial(one_step, run)
    for module in callers:
        module.rollout_loss = loss


def bind(run):
    _bind(run, sys.modules[__name__])


def pair(run):
    """Single-node layout. A worker sees only its own objective and two local GPUs."""
    if run not in PAIR_RUNS:
        raise ValueError("Unknown loss")
    return SimpleNamespace(
        RUN=run,
        RUNS={run: PAIR_RUNS[run]},
        DEVICES={run: (0, 1)},
        PARAMETERS=PARAMETERS,
        STOP=STOP,
        build=build,
        schedule=schedule,
        rank_slice=rank_slice,
    )


def bind_pair(run):
    """Use exactly the same probe and optimizer loss as the original eight-GPU preflight."""
    config = pair(run)
    _bind(run, config)
    return config


def fit_artifacts(run, end=None):
    """Read the frozen E5 output contract without changing the caller's run config."""
    from forecast import e5_run

    schedule(run)
    if e5_run.e5 is reference:
        yield from e5_run.artifacts("xxl-1.6m", end)
    elif e5_run.e5 is sys.modules[__name__] or e5_run.e5 == pair(run):
        yield from e5_run.artifacts(run, end)
    else:
        raise ValueError("Wrong job configuration")


def assignments():
    """Split entire checkpoint panels between evaluators. Alternate first pick each round."""
    plan = schedule("rmse")
    for i, step in enumerate(range(plan.recover_every, plan.updates + 1, plan.recover_every)):
        for j, run in enumerate(RUNS):
            yield EVALUATORS[(i + j) % 2], run, step


def grid_keys(run, step, *, terminal=False):
    from forecast.exports import cohort

    plan = schedule(run)
    if not 0 < step <= plan.updates or step % plan.recover_every:
        raise ValueError("Not a recovery checkpoint")
    prefix = f"grid/{run}/{step:06}/"
    # At selection steps the fit can terminate early. Reuse its native terminal
    # trajectories once complete, never run a second inference for that endpoint.
    if not terminal:
        for mode in ("warm", "cold"):
            for case in cohort("validation"):
                yield prefix + f"{mode}/{case.sid}.npz"
    yield prefix + "scores.json"
