"""Native cold-start experiment: immutable panel, executable selection and adaptive clock."""

from dataclasses import dataclass, field
from math import isclose, isfinite

from . import variant

PANEL = tuple((sid, arm) for sid in ("00194", "00222") for arm in ("base", "seam", "wall", "y48"))
PROBES = (1, 10, 50, 100)
TAGS = (0, *(10000 + step for step in PROBES), *range(1, 9))
FIELDS = (
    "elc_M0",
    "ion_M0",
    "elc_M1",
    "ion_M1",
    "elc_M2par",
    "ion_M2par",
    "elc_M2perp",
    "ion_M2perp",
    "field",
)
BUILD = "a34ac6aeb0bfea41fc2d6f5eecb49f9531f5f0c6"
PINS = {
    "pilot": "30d65d93c0713ac7ab585409471368f931690f307f058c9a7568c994d39bfddc",
    "base/libg0gyrokinetic.so": "a65883a055079b8b57a92b2caff359ea63b4e4c195ff75cb92cce05b5002a991",
    "seam/libg0gyrokinetic.so": "3861021f0493ba2b82bccf68808eb4c292f4959256360bd62866a328b4dcd139",
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def lane(sid, arm):
    require((sid, arm) in PANEL, "not a kinetic startup lane")
    return f"{sid}-{arm}"


def command(sid, arm):
    lane(sid, arm)
    return ["-g", *variant.options(sid, arm)]


def library(arm):
    require(arm in {a for _, a in PANEL}, "unknown intervention")
    return "seam" if arm == "seam" else "base"


def names(tag):
    require(tag in TAGS, "unexpected DG output")
    return [f"tcv-{name}_{tag}.gkyl" for name in FIELDS]


@dataclass
class Clock:
    """Parse accepted steps, not printed rounded times or attempted steps.

    The native trigger is advanced by addition, not multiplication. Probe tags
    are observations of existing steps and must never count as 2 µs crossings.
    """

    sid: str
    arm: str
    configured: bool = False
    started: bool = False
    ended: bool = False
    steps: int = 0
    now: float = 0.0
    next_output: float = 0.003 / 1500
    frame: int = 0
    calls: int | None = None
    rhs: int | None = None
    samples: list[tuple[int, float]] = field(default_factory=list)

    def __post_init__(self):
        lane(self.sid, self.arm)

    def observe(self, tag):
        require(
            len(self.samples) < len(TAGS) and TAGS[len(self.samples)] == tag, "wrong sample order"
        )
        self.samples.append((tag, self.now))
        return tag

    def event(self, line):
        words = line.strip().split()
        if not words:
            return None
        if words[0] == "COLD":
            require(
                not self.configured and len(words) == 13 and words[1] == self.arm,
                "wrong native setup",
            )
            grid = [36, 48 if self.arm == "y48" else 24, 16, 12, 8]
            require(
                list(map(int, words[2:8])) == [1, *grid]
                and list(map(float, words[8:]))
                == [
                    -0.6 if self.sid == "00194" else 0.6,
                    1.0e6,
                    0.0,
                    14 if self.arm == "wall" else 13,
                    0.003,
                ],
                "wrong backend, grid, shape, heating, boundary or clock",
            )
            self.configured = True
        elif words[:3] == ["Starting", "main", "loop"]:
            require(self.configured and not self.started, "duplicate or unconfigured start")
            self.started = True
            return self.observe(0)
        elif words[0] == "STEP":
            require(
                self.started and not self.ended and self.frame < 8 and len(words) == 6,
                "step outside native trajectory",
            )
            n = int(words[1])
            t, dt, suggested = map(float, words[2:5])
            require(
                n == self.steps + 1
                and 0 < dt < 1.0e-7
                and isfinite(suggested)
                and suggested > 0
                and t > self.now
                and isclose(t, self.now + dt, rel_tol=0, abs_tol=1.0e-19),
                "skipped step or changed timestep",
            )
            output = t >= self.next_output
            require(int(words[5]) == 1 + self.frame + int(output), "native output trigger mismatch")
            self.steps = n
            self.now = t
            if output:
                self.frame += 1
                self.next_output += 0.003 / 1500
                return self.observe(self.frame)
            if n in PROBES:
                return self.observe(10000 + n)
        elif words[0] == "COLD_END":
            require(
                not self.ended
                and self.frame == 8
                and len(words) == 4
                and int(words[1]) == self.steps
                and float(words[2]) == self.now
                and int(words[3]) == 9,
                "bad trajectory end",
            )
            self.ended = True
        elif words[:4] == ["Number", "of", "update", "calls"]:
            require(self.calls is None and len(words) == 5, "bad update count")
            self.calls = int(words[-1])
        elif words[:4] == ["Number", "of", "forward-Euler", "calls"]:
            require(self.rhs is None and len(words) == 5, "bad RHS count")
            self.rhs = int(words[-1])
        return None

    def complete(self):
        return (
            self.ended
            and self.calls == self.steps
            and self.rhs is not None
            and self.rhs >= 3 * self.steps
            and tuple(t for t, _ in self.samples) == TAGS
        )
