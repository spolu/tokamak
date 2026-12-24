"""Failure-only diagnostics around the unchanged E5 parity test. No second forward or collective."""

import json
import math

import torch

from forecast import e5_probe


def scalar(value):
    value = float(value)
    return value if math.isfinite(value) else str(value)


@torch.no_grad()
def gradients(model, flat):
    """Check the exact flattened gradient the probe used. Accumulate norms in FP64 on CPU."""
    offset = bad = 0
    first = None
    norm = 0.0
    for name, param in model.named_parameters():
        end = offset + param.numel()
        for chunk in flat[offset:end].split(1 << 20):
            x = chunk.detach().cpu().double()
            count = x.numel() - int(torch.isfinite(x).sum())
            if count and first is None:
                first = name
            bad += count
            norm = math.hypot(norm, float(torch.linalg.vector_norm(x)))
        offset = end
    if offset != flat.numel():
        raise ValueError("Gradient layout changed")
    return {"nonfinite": bad, "first_parameter": first, "norm_fp64": scalar(norm)}


def failure_report(error):
    """Read only the four reported scalars and their source gradients, not frame contents."""
    tb = error.__traceback__
    while tb and tb.tb_frame.f_code is not e5_probe.parity.__code__:
        tb = tb.tb_next
    if tb is None or str(error) != "Nonfinite parity check":
        return None
    # The original probe broadcasts rank zero's scalars before raising. Report the
    # actual failed values, not recomputed estimates. No hooks on the successful path.
    state = tb.tb_frame.f_locals
    row = {"rank": state["rank"], "world": state["world"]}
    for key, name in (("a", "fp32"), ("b", "bf16"), ("delta", "relative"), ("cosine", "cosine")):
        row[name] = scalar(state[key])
    row["reduced_bf16_gradient"] = gradients(state["model"], state["flat"])
    if state["rank"] == 0:
        row["reference_gradient"] = gradients(state["model"], state["grad"])
    return row


def run(*args, **kwargs):
    """Optional entry point for a future probe. Never suppress the original failure."""
    try:
        return e5_probe.run(*args, **kwargs)
    except ValueError as error:
        try:
            row = failure_report(error)
            if row is not None:
                print(
                    "parity_failure", json.dumps(row, allow_nan=False, sort_keys=True), flush=True
                )
        except Exception as diagnostic_error:  # noqa: BLE001 - preserve the original probe failure
            print("parity_diagnostic_error", type(diagnostic_error).__name__, flush=True)
        raise
