"""Frozen replay endpoints. Storage paths are local and never supplied by the viewer."""

from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PRIVATE = ROOT / ".private" / "eddies"


@dataclass(frozen=True)
class Profile:
    size: str
    targets: int
    width: int
    parameters: int
    revision: str

    @property
    def budget(self):
        return "1M" if self.targets == 1_000_000 else f"{self.targets // 1000}k"

    @property
    def label(self):
        return f"{self.size.upper()} · {self.budget}"

    @property
    def folder(self):
        # Preserve the original M viewer, movies and trajectory cache in place.
        return PRIVATE if self.size == "m" else PRIVATE / f"{self.size}-{self.budget.lower()}"


M = Profile("m", 200_000, 192, 3_615_240, "99fd7a71faf399b70070cc15c0978628fda01347")
XL = Profile("xl", 400_000, 544, 28_049_704, "bf8193adb78bb4f449056cbe7c467afe3f9d6140")
XL_1M = Profile("xl", 1_000_000, 544, 28_049_704, "eaebfef053b3c9c405ad5012b1b2e2a77f424e54")
PROFILES = {"m-200k": M, "xl-400k": XL, "xl-1m": XL_1M}
