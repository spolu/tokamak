"""Use only authenticated B/P cold origins, signed packets and the first two intervals."""

from pathlib import Path

from gyrofluid import inputs
from gyrofluid.buffer import panel, reduce
from gyrofluid.spatial.score import require
from gyrofluid.twist import run


def prepare(root, prior, inner, buffer):
    inputs.guard(root, prior, inner, buffer, Path(__file__).parent)
    _, data, records = reduce.archive(root, prior, inner, buffer)
    require(
        len(records) == 32
        and all(r["exit"] == (0 if req[3] == "P" else 3) for req, r in records.items()),
        "previous panel",
    )
    out = {}
    for start in run.STARTS:
        packet, geo, clock = map(str, run.paths(start))
        out[packet] = data[packet]
        out[geo] = data[geo]
        out[clock] = b"".join(data[clock].splitlines(keepends=True)[:3])
        run.clocks(start, out[clock])
        if start in run.PROBES:
            src, _, t = map(str, run.paths((start[0], "cold", 0)))
            require(out[clock] == out[t], "off-clock intervention")
            panel.inspect(panel.decode(out[src]), panel.decode(out[packet]), *run.PROBES[start])
    require(len(out) == 38, "input roster")
    return out
