"""Frozen growth, phase and onset criteria. No shifts or fitted gains."""

import numpy as np

from gyrofluid import inputs, response
from gyrofluid.atlas import run as atlas
from gyrofluid.inner import run
from gyrofluid.ladder.cases import MODES
from gyrofluid.spatial.score import ratio, require

COLUMNS = ("run", "arm", "origin", "scheme", "sub")


def label(req):
    return dict(zip(COLUMNS, req, strict=True))


def spectrum(a):
    require(a.shape == (36, 24, 16) and np.isfinite(a).all(), "density layout")
    center = a - a[:, :1]
    center -= center.mean(axis=1, keepdims=True)
    modes = np.fft.rfft(center, axis=1, norm="forward")[:, 1:]
    p = abs(modes) ** 2
    p[:, :-1] *= 2
    power = p.mean(axis=(0, 2))
    rms = np.sqrt(power.sum())
    np.testing.assert_allclose(rms, np.sqrt(np.mean(center**2)), atol=2e-16, rtol=2e-14)
    return (
        modes,
        power,
        {
            "rms": rms,
            "power": power.sum(),
            "peak": int(power.argmax()) + 1 if rms else None,
            "peak_share": ratio(power.max(), rms**2),
            "x01_share": ratio(p[:2].sum(), p.sum()),
        },
    )


def overlap(a, b):
    x, p, model = spectrum(a)
    y, q, ref = spectrum(b)
    modes = []
    for i, (l, r) in enumerate(zip(p, q, strict=True)):
        dot = np.vdot(x[:, i], y[:, i])
        scale = np.linalg.norm(x[:, i]) * np.linalg.norm(y[:, i])
        modes.append(
            {
                "k": i + 1,
                "amp": np.sqrt(l),
                "ref": np.sqrt(r),
                "share": ratio(l, p.sum()),
                "ref_share": ratio(r, q.sum()),
                "signed": ratio(dot.real, scale),
                "coherence": ratio(abs(dot), scale),
                "angle_deg": float(np.angle(dot, deg=True)) if abs(dot) else None,
            }
        )
    diff = a - b
    norm = np.sqrt(np.mean((diff - diff.mean(axis=1, keepdims=True)) ** 2))
    return model | {"ref_" + k: v for k, v in ref.items()} | {
        "relative": ratio(norm, ref["rms"])
    }, modes


def control(lane, prior, old):
    """The G run is the paired no-action control only before the first G change."""
    sid, arm, first, scheme, sub = lane.req
    require((scheme, sub) == ("G", 1000), "wrong control")
    q = old / atlas.name(lane.req)
    path = prior / "fetched/out" / f"{sid}_24_{first}_{arm}_4_1000"
    inputs.guard(q, path, lane.path)
    source = response.load(q / "trace.csv")
    cuts = np.fromfile(q / "cuts.f64", "<f8").reshape(len(source), 36, 24, 11)
    before = lane.inner["first"]
    full = None

    def rel(a, b):
        return ratio(np.linalg.norm(a - b), np.linalg.norm(b))

    if len(lane.trace) > 1:
        full = rel(
            np.fromfile(lane.path / "handoff.f64", "<f8"), np.fromfile(path / "final.f64", "<f8")
        )
    out = []
    for i, (v, c) in enumerate(zip(source, cuts, strict=True), start=1):
        r = {
            "run": sid,
            "arm": arm,
            "frame": first + i,
            "prior_time_us": 1e6 * v["time_s"],
            "available": int(i < len(lane.trace)),
            "unmodified": 0,
            "full_l2": None,
            "cut_l2": None,
            "midplane_fluct_l2": None,
            "rms_relative": None,
            "ok": 0,
        }
        if i < len(lane.trace):
            require(
                v["time_s"] == lane.times[i] and v["step"] == (i - 1) * sub, "off-clock baseline"
            )
            raw = before is None or before >= i * sub
            a, b = (w[..., 0] for w in (lane.cuts[i], c))
            rms = ratio(abs(lane.trace[i]["ne_rms"] - v["ne_rms"]), v["ne_rms"])
            cut = rel(lane.cuts[i], c)
            r.update(
                unmodified=int(raw),
                full_l2=full if i == 1 else None,
                cut_l2=cut,
                midplane_fluct_l2=rel(a - a.mean(-1, keepdims=True), b - b.mean(-1, keepdims=True)),
                rms_relative=rms,
                ok=int(raw and full <= 1e-9 and cut <= 1e-6 and rms is not None and rms <= 1e-6),
            )
        out.append(r)
    if arm == "radial":
        require(len(out) == 3, "old overlap changed")
    return out


def compare(req, baseline, model, controls):
    """Use all originally available endpoints, including those now missing."""
    sid, arm, first, scheme, sub = req
    require(
        arm == "radial" and scheme in ("V", "B") and sub in (1000, 2000),
        "not a measured comparison",
    )
    result = []
    for i, c in enumerate(controls, 1):
        f = first + i
        require(f == c["frame"] and sid == c["run"] and arm == c["arm"], "wrong comparison")
        entry = label(req) | {
            "frame": f,
            "k": MODES[sid],
            "time_us": c["prior_time_us"],
            "baseline_ok": c["ok"],
            "available": int(f in model),
            "physical": None,
            "baseline_amp": None,
            "amplitude": None,
            "ref_amp": None,
            "relative_amplitude": None,
            "old_cosine": None,
            "cosine": None,
            "delta_cosine": None,
            "amplitude_ok": None,
            "phase_ok": None,
            "preserved": None,
        }
        if c["ok"]:
            entry.update(
                baseline_amp=baseline[f]["amp"],
                old_cosine=baseline[f]["signed"],
                ref_amp=baseline[f]["ref"],
            )
        if f in model:
            a = model[f]
            entry.update(
                physical=a["physical"], amplitude=a["amp"], cosine=a["signed"], ref_amp=a["ref"]
            )
        if c["ok"] and f in model:
            b = baseline[f]
            require(
                a["ref"] == b["ref"] and a["time_us"] == b["time_us"] == c["prior_time_us"],
                "not paired",
            )
            amp = ratio(a["amp"], b["amp"])
            change = (
                a["signed"] - b["signed"]
                if a["signed"] is not None and b["signed"] is not None
                else None
            )
            hit = amp is not None and 0.5 <= amp <= 2
            phase = change is not None and change >= -0.1
            entry.update(
                relative_amplitude=amp,
                delta_cosine=change,
                amplitude_ok=int(hit),
                phase_ok=int(phase),
                preserved=int(hit and phase),
            )
        if f not in model:
            entry["preserved"] = 0
        result.append(entry)
    return result


def onset(req, model, reference):
    require(
        req[1] == "cold" and sorted(reference) == list(range(run.LAST + 1)), "incomplete reference"
    )
    result = label(req)
    for key, level in (("weak", 1.0e-4), ("strong", 1.0e-2)):

        def first(series, threshold=level):
            return next((i for i in sorted(series) if series[i] > threshold), None)

        a, b = first(model), first(reference)
        lag = a - b if a is not None and b is not None else None
        result[key] = a
        result["ref_" + key] = b
        result["lag_" + key] = lag
    value = ratio(model[run.LAST], reference[run.LAST]) if run.LAST in model else None
    result["final_ratio"] = value
    lag = result["lag_strong"]
    result["onset_pass"] = int(
        lag is not None and abs(lag) <= 1 and value is not None and 0.5 <= value <= 2
    )
    return result


def summary(runs, compared, cold, *, candidate="V"):
    require(candidate in ("V", "B"), "not a vertex scheme")
    result = []
    for sid, arm, tag in run.STARTS:

        def take(records, sid=sid, arm=arm):
            return [
                r
                for r in records
                if r["run"] == sid and r["arm"] == arm and r["scheme"] == candidate
            ]

        tested = take(runs)
        require(sorted(r["sub"] for r in tested) == [1000, 2000], "missing V contrast")
        both = int(all(r["physical_completion"] for r in tested))
        entries = take(compared if arm == "radial" else cold)
        if arm == "radial":
            require(len(entries) == 6, "growth roster")
            outcome = (
                None
                if any(r["preserved"] is None for r in entries)
                else int(all(r["preserved"] for r in entries))
            )
        else:
            require(len(entries) == 2, "cold roster")
            outcome = int(all(r["onset_pass"] for r in entries))
        result.append(
            {
                "run": sid,
                "arm": arm,
                "origin": tag,
                "both_numerical": int(all(r["status"] == "complete" for r in tested)),
                "both_physical": both,
                "test": "growth" if arm == "radial" else "onset",
                "test_pass": outcome,
                "all_pass": int(bool(both and outcome)),
            }
        )
    return result
