"""Render the presentation layer from the two approved HTML exports. No I/O to the network."""

import base64
import hashlib
import json
import re
from pathlib import Path

HERE = Path(__file__).parent


def replace(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"Unexpected viewer template: {old[:35]}")
    return text.replace(old, new)


def add_frames(html, clips):
    """Include just verified clip digests. The player runs inside the existing hashed script."""
    from eddies.fields import LABELS
    from frame_clip import FIELDS

    atlas = json.loads(html.split("const data=")[1].split(";\n")[0])
    training = {c["run"]: c for c in atlas["cases"]}
    expected = set()
    for c in atlas["dense"]["cases"]:
        expected.add(c["run"] + "-1000")
        if c["kind"] != "pilot":
            continue
        r = training[c["original"]]
        end = round(r["B"]["12"][1] / 2)
        stop = min(end, 1000)
        if r["stop"] != stop or any(r[k] != c[k] for k in ("k", "d", "p")):
            raise ValueError("Mismatched training coordinate or clock")
        expected.update((f"{c['run']}-{stop}", f"{r['run']}-{stop}", f"{r['run']}-{end}"))
    if (
        len(expected) != 1459
        or expected != set(clips)
        or not all(
            re.fullmatch(r"(?:d\d{4}|\d{5})-\d{3,4}", k) and re.fullmatch("[0-9a-f]{64}", digest)
            for k, digest in clips.items()
        )
    ):
        raise ValueError("Incomplete or unexpected atlas clips")

    player = (HERE / "frames.js").read_text()
    raster = HERE.parents[3] / "e1/eddies/raster.js"
    player = replace(player, "/*RASTER*/\n", raster.read_text())
    player = replace(player, "CLIP_FIELDS", json.dumps([LABELS[k] for k in FIELDS]))
    player = replace(player, "CLIP_HASHES", json.dumps(clips, sort_keys=True, separators=(",", ":")))
    html = replace(html, "</script>", "\n" + player + "</script>")
    html = replace(html, "</main>", "</main>" + (HERE / "frames.html").read_text())
    html = replace(html, "</style>", (HERE / "frames.css").read_text() + "</style>")
    html = replace(
        html,
        "Click to pin.",
        "Click to pin. Double-click to play frames.",
    )
    html = replace(
        html,
        '<div id="info" aria-live="polite"></div>',
        '<div class="frameAction"><div id="info" aria-live="polite"></div>'
        '<button id="openFrames" aria-haspopup="dialog">▶ View frames</button></div>',
    )
    return replace(html, "img-src data:", "img-src data:; connect-src 'self'")


def render(html, name, *, clips=None):
    if clips is not None:
        if name != "shaping":
            raise ValueError("Atlas clips require the shaping viewer")
        html = add_frames(html, clips)
    if name == "eddies":
        css = "eddy.css"
        html = replace(
            html,
            "Gkeyll TCV Miller scan · A. C. D. Hoffmann et al. · Private research view · Not for\n          redistribution",
            "Gkeyll TCV Miller scan · Co-author: Antoine C. D. Hoffmann · Scientific, non-commercial use",
        )
        html = replace(
            html,
            "Missing local map. Keep index.html beside the maps folder, or open midplane.html.",
            "Could not load this map. Check your connection and try again.",
        )
        html = replace(html, "// Offline only. All slices", "// All slices")
        html = replace(
            html,
            "TCV &nbsp; / &nbsp; Turbulence",
            '<a href="../index.html" title="Both viewers">TCV Miller scan</a> &nbsp; / &nbsp; Turbulence',
        )
    elif name == "shaping":
        css = "shape.css"
        html = replace(
            html,
            "Antoine C. D. Hoffmann et al. · TCV Miller scan · doi:10.5281/zenodo.20146930 · Private scientific use. No held-out measurements.",
            'Co-author: Antoine C. D. Hoffmann · Gkeyll TCV Miller scan · <a href="https://doi.org/10.5281/zenodo.20146930">Dataset</a> · <a href="https://doi.org/10.1088/1741-4326/ae4eff">Paper</a> · Scientific, non-commercial use. No held-out measurements.',
        )
        html = replace(
            html,
            "<p>TCV MILLER SCAN &nbsp; / &nbsp; GKEYLL</p>",
            '<p><a href="../index.html" title="Both viewers">TCV MILLER SCAN</a> &nbsp; / &nbsp; GKEYLL</p>',
        )
        html = replace(html, "img-src data:", "img-src data:; base-uri 'none'; form-action 'none'")
    else:
        raise ValueError("Unknown viewer")
    # Only the eddy viewer loads additional scripts: its relative maps/ slices.
    (script,) = re.findall(r"<script>(.*?)</script>", html, re.DOTALL)
    digest = base64.b64encode(hashlib.sha256(script.encode()).digest()).decode()
    old = "script-src 'unsafe-inline'" + (" file:" if name == "eddies" else "")
    new = "script-src " + ("'self' " if name == "eddies" else "") + f"'sha256-{digest}'"
    html = replace(html, old, new)
    return replace(html, "</style>", (HERE / css).read_text() + "</style>")
