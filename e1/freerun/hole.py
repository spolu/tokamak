"""E5 ion-temperature dip at the outboard midplane. Evaluation only, physical moment9 input."""

from collections import Counter

import numpy as np
from e0 import floor
from e0.physics import EV, MASS

from forecast.exports import cohort

from . import radial

CELLS = (5, 10, 15)
METRICS = ("D", "H", "Hpar", "Hperp")


def sign(series):
    info = floor.block_check(series)
    if info["under_sampled"] or info["drift_flag"] or abs(series.mean()) <= 2 * info["block_se"]:
        return "unresolved", info
    return ("positive" if series.mean() > 0 else "negative"), info


def measure(fields, geometry, *, baseline=False, failure=""):
    """One aligned 100-frame window, or the one/four/eight real frames of a held-input baseline."""
    if failure:
        return {"missing": failure}
    if len(fields) not in ((1, 4, 8) if baseline else (100,)):
        return {"missing": "incomplete_window"}
    cut = radial.midplane(fields, geometry, CELLS)
    # Ion support only. Electron validity is checked separately, not used to filter Ti.
    n, m1, m2par, m2perp = (cut.fields[:, i] for i in (1, 3, 5, 7))
    if not np.isfinite(cut.fields).all():
        return {"missing": "nonfinite"}
    if (n <= 0).any():
        return {"missing": "nonpositive_ion_density"}
    # Convert each cell first, then take the Jacobian/trapezoidal binormal mean.
    par = MASS["ion"] / EV * (m2par / n - (m1 / n) ** 2)
    perp = MASS["ion"] / (2 * EV) * m2perp / n
    t, tp, tt = [(x * cut.weight).sum(axis=-1) for x in ((par + 2 * perp) / 3, par, perp)]
    if not np.isfinite([t, tp, tt]).all():
        return {"missing": "nonfinite_temperature"}
    drop = t[:, 0] - t[:, 1]
    h, hp, ht = (x[:, 2] - x[:, 1] for x in (t, tp, tt))
    np.testing.assert_allclose(h, (hp + 2 * ht) / 3, atol=1e-10)
    result = {
        "missing": "",
        "inside": float(t[:, 1].mean()),
        "outside": float(t[:, 2].mean()),
        **{k: float(x.mean()) for k, x in zip(METRICS, (drop, h, hp, ht), strict=True)},
    }
    if baseline:
        return result  # Repetition does not add independent samples.
    result["H_blocks"] = h.reshape(5, 20).mean(axis=1).tolist()
    for name, series in (("D", drop), ("H", h)):
        result[name + "_sign"], result[name + "_check"] = sign(series)
    signs = {result["D_sign"], result["H_sign"]}
    result["hole"] = (
        "present" if signs == {"positive"} else "absent" if "negative" in signs else "inconclusive"
    )
    return result


def classify(truth, forecast):
    if truth["missing"] or forecast["missing"]:
        return "missing"
    pair = truth["hole"], forecast["hole"]
    if "inconclusive" in pair:
        return "inconclusive"
    return {
        ("present", "present"): "hit",
        ("present", "absent"): "miss",
        ("absent", "present"): "false_positive",
        ("absent", "absent"): "correct_absence",
    }[pair]


def summarize(panel):
    """One checkpoint and window. Do not rank using a convenient subset of the 16 cases."""
    if set(panel) != {c.sid for c in cohort("validation")}:
        raise ValueError("Need the complete validation roster")
    labels = {sid: classify(r["B"], r["C"]) for sid, r in panel.items()}
    complete = [r for r in panel.values() if not any(r[k]["missing"] for k in ("A", "B", "C", "I"))]
    result = {"by_run": labels, "counts": dict(Counter(labels.values())), "support": len(complete)}
    if len(complete) != len(panel):
        return result
    for metric in METRICS:
        scores = {}
        for k in ("A", "C", "I"):
            errors = [abs(r[k][metric] - r["B"][metric]) for r in complete]
            scores[k] = {"median": float(np.median(errors)), "p90": float(np.quantile(errors, 0.9))}
        prediction = scores["C"]["median"]
        repetition = scores["I"]["median"]
        scores["vs_input"] = (
            "better" if prediction < repetition else "worse" if prediction > repetition else "tied"
        )
        scores["vs_variability"] = "within" if prediction <= scores["A"]["median"] else "above"
        result[metric] = scores
    return result
