"""Build an explicit, collocated GEM variant using the installed BOUT++ example flags."""

import shlex
import subprocess
from pathlib import Path


def build():
    # Run inside bout/build/examples/gyro-gem. Do not edit the upstream checkout.
    src = Path("../../../examples/gyro-gem/gem.cxx").read_text()
    if src.count("CELL_YLOW") != 20:
        raise ValueError("Wrong baseline for collocation")
    Path("collocated.cxx").write_text(src.replace("CELL_YLOW", "CELL_CENTRE"))
    base = Path("CMakeFiles/gyro-gem.dir")
    flags = " ".join(
        k.split(" = ", 1)[1]
        for k in (base / "flags.make").read_text().splitlines()
        if k.startswith("CXX_") and " = " in k
    )
    cmd = shlex.split((base / "link.txt").read_text().strip())
    cmd[cmd.index("gyro-gem")] = "gem-co"
    cmd[cmd.index("CMakeFiles/gyro-gem.dir/gem.cxx.o")] = "collocated.cxx"
    subprocess.run(cmd[:1] + shlex.split(flags) + cmd[1:], check=True)


if __name__ == "__main__":
    build()
