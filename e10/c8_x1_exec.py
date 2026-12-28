#!/usr/bin/python3 -B
"""X1 single-rank exec adapter. Keep the PID across exec for the independent CUDA check."""

import hashlib
import json
import os
import re
import sys
from pathlib import Path


def main():
    home = Path("/srv/twins/e1")
    cwd = Path.cwd()
    key = cwd.parent.name
    if (
        cwd.parent.parent != home / "run"
        or cwd.name not in ("init", "live")
        or len(sys.argv) != 6
        or sys.argv[1:5] != ["-g", "-r", "505", "-o"]
    ):
        raise SystemExit("Unexpected X1 invocation")
    ready = json.loads((home / "run/ready").read_bytes())
    device = ready["assignment"][key]
    binary = home / "runtime/x1"
    with binary.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != ready["program"]:
            raise SystemExit("Solver changed")
    if not re.fullmatch(r"GPU-[0-9a-fA-F-]{36}", device):
        raise SystemExit("GPU identity")
    with (cwd / "solver.pid").open("x") as f:
        print(os.getpid(), file=f)
    env = os.environ | {"CUDA_VISIBLE_DEVICES": device, "CUDA_DEVICE_ORDER": "PCI_BUS_ID"}
    os.execve(binary, [str(binary), *sys.argv[1:]], env)


if __name__ == "__main__":
    main()
