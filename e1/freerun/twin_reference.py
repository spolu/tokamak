"""E3-2b reference alignment. Do not select or refit any model."""

import numpy as np
import torch

from forecast.data import FIELDS, GRID
from forecast.exports import cohort

from . import inputs, runner, score, setup, twins


@torch.inference_mode()
def forecast(model, scales, run, start, guard):
    """Same FP32 four-frame feedback as E3-2, ending at the sixteenth saved lead."""
    if model.training or torch.backends.cuda.matmul.allow_tf32:
        raise ValueError("Require FP32 evaluation")
    device = next(model.parameters()).device

    def transform(scale, x, axis):
        return torch.from_numpy(scale.apply(x, axis)).to(device)

    hist = transform(scales.fields, run.fields[start - 3 : start + 1], 1)
    g = transform(scales.geometry, run.geometry, 0)
    controls = transform(scales.controls, run.controls, 0)
    out = []
    with torch.autocast(device.type, enabled=False):
        for _ in range(twins.LEADS):
            guard()
            pred = model(hist[None], g[None], controls[None])
            if pred.dtype != torch.float32 or pred.shape != (1, len(FIELDS), *GRID):
                raise ValueError("Output contract changed")
            out.append(pred[0].cpu().numpy().copy())
            if runner.stop_reason(out[-1]):
                break
            hist = torch.cat((hist[1:], pred))
    return np.stack(out)


def align(panel, run, row, archive):
    sid = run.case.sid
    times = twins.clocks(sid, row)
    (pos,) = np.flatnonzero(run.frame == row["origin"])
    window = slice(pos, pos + len(times))
    if (
        run.case not in cohort("validation")
        or row["marker"] != run.marker_sha256
        or run.marker_sha256 != panel.validation[cohort("validation").index(run.case)]
        or not np.array_equal(run.time_s[window], times)
        or not np.array_equal(run.frame[pos - 3 : pos + 1], row["observations"])
        or inputs.origin(run.frame, run.time_s, run.revision) != pos + int(sid == "00225")
        or not np.array_equal(run.fields[window], (archive[..., 0] / np.sqrt(8)).astype("f4"))
    ):
        raise ValueError("Native archive and forecast export disagree")
    return pos


def references(root, source, sid, row, archive, guard):
    setup.frozen()
    panel = inputs.prepare(root)
    (case,) = (c for c in cohort("validation") if c.sid == sid)
    run = panel.load(root, case)
    start = align(panel, run, row, archive)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(2)
    result = {}
    for name in inputs.endpoints():
        guard()
        if row["old_origin"] == row["origin"]:
            with np.load(source / (name + ".npz"), allow_pickle=False) as record:
                z, reason = score.unpack(record, run, name)
            if reason:
                raise ValueError("Original trajectory failed")
            result[name] = z[: twins.LEADS]
        else:
            model = inputs.restore(source, name, panel).to("cuda:0")
            result[name] = forecast(model, panel.scales, run, start, guard)
            del model
    return result
