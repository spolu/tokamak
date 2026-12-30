"""Paired CPU first-step check. Keep native p1 means AND slopes for all nine fields."""

import json
import os
import shutil
import subprocess
import time
from pathlib import Path

from variant import options


def check(sid, arm):
    folder = Path(sid + "-" + arm)
    dest = Path(os.environ["OUT"]) / folder
    folder.mkdir()
    dest.mkdir()
    start = time.monotonic()
    env = os.environ.copy()
    env.update(
        TCV_ARM=arm,
        LD_LIBRARY_PATH=":".join(
            str(p.resolve())
            for p in (dest.parent / arm, Path("deps/blas/lib"), Path("deps/superlu/lib"))
        ),
    )
    with (dest / "pilot.log").open("xb") as log:
        proc = subprocess.run(
            ["timeout", "-k", "15s", "480s", dest.parent / "pilot", *options(sid, arm)],
            env=env,
            cwd=folder,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=False,
        )
    elapsed = time.monotonic() - start
    log = (dest / "pilot.log").read_text()
    expected = [
        f"tcv-{field}_{frame}.gkyl"
        for field in (
            "field",
            *(s + "_" + v for s in ("elc", "ion") for v in ("M0", "M1", "M2par", "M2perp")),
        )
        for frame in (0, 10001)
    ]
    found = [f for f in expected if (folder / f).is_file()]
    for f in found:
        shutil.copyfile(folder / f, dest / f)
    receipt = {"status": proc.returncode, "seconds": elapsed, "files": found}
    (dest / "receipt.json").write_text(json.dumps(receipt, sort_keys=True))
    print(folder, proc.returncode, len(found), round(elapsed, 2), flush=True)
    return proc.returncode == 0 and "COLD_END 1 " in log and len(found) == 18


if __name__ == "__main__":
    # Do not put two full kinetic states into memory together. Bound the preflight.
    for run in ("00194", "00222"):
        for control in ("base", "seam"):
            if not check(run, control):
                raise SystemExit(1)
