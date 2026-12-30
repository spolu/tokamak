"""Fetch only the SHA-256-pinned CUDA compiler and runtime components for SM90."""

import hashlib
import json
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from variant import REDIST, checked


def fetch(item):
    key, rec = item
    rel = rec["relative_path"]
    if not (
        rel.startswith(key + "/linux-x86_64/")
        and re.fullmatch("[a-z0-9_./-]+", rel)
        and ".." not in rel
    ):
        raise ValueError("bad component name")
    product = "cudss" if key == "libcudss" else "cuda"
    url = "https://developer.download.nvidia.com/compute/" + product + "/redist/" + rel
    target = Path("tmp", key + ".tar.xz")
    subprocess.run(
        [
            "curl",
            "-q",
            "-fsSL",
            "--retry",
            "3",
            "--proto",
            "=https",
            "--proto-redir",
            "=https",
            "--max-time",
            "300",
            "--max-filesize",
            str(rec["size"]),
            "--output",
            target,
            url,
        ],
        check=True,
    )
    with target.open("rb") as f:
        if (
            target.stat().st_size != int(rec["size"])
            or hashlib.file_digest(f, "sha256").hexdigest() != rec["sha256"]
        ):
            raise ValueError("component integrity")
    print("verified", key, flush=True)
    return target


if __name__ == "__main__":
    files = json.loads(checked(Path(sys.argv[1]).read_bytes(), REDIST))
    with ThreadPoolExecutor(5) as pool:
        for path in pool.map(fetch, files.items()):
            subprocess.run(
                ["tar", "-xJf", path, "--strip-components=1", "-C", "cuda", "--no-same-owner"],
                check=True,
            )
