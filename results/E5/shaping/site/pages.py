"""Render the presentation layer from the two approved HTML exports. No I/O to the network."""

import base64
import hashlib
import re
from pathlib import Path

HERE = Path(__file__).parent


def replace(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"Unexpected viewer template: {old[:35]}")
    return text.replace(old, new)


def render(html, name):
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
