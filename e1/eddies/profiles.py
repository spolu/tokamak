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
    panel: str = "train32"
    depth: int = 6
    batch: int = 4
    objective: str = "mse"
    run: str | None = None
    history: int = 4
    mlp_width: int | None = None
    world: int | None = None

    @property
    def budget(self):
        if self.targets >= 1_000_000:
            return f"{self.targets / 1_000_000:g}M"
        return f"{self.targets // 1000}k"

    @property
    def key(self):
        return f"{self.size}-{self.budget.lower()}"

    @property
    def name(self):
        if self.size == "dxl-mse-c8":
            return "Deep XL MSE C8"
        return "Deep XXL" if self.size == "xxl-d12" else self.size.upper()

    @property
    def label(self):
        return f"{self.name} · {self.budget}"

    @property
    def folder(self):
        # Preserve the original M viewer, movies and trajectory cache in place.
        return PRIVATE if self.size == "m" else PRIVATE / self.key


M = Profile("m", 200_000, 192, 3_615_240, "99fd7a71faf399b70070cc15c0978628fda01347")
XL = Profile("xl", 400_000, 544, 28_049_704, "bf8193adb78bb4f449056cbe7c467afe3f9d6140")
XL_1M = Profile("xl", 1_000_000, 544, 28_049_704, "eaebfef053b3c9c405ad5012b1b2e2a77f424e54")
XXL = Profile(
    "xxl", 1_600_000, 1024, 95_958_088, "67a291814935e8ff35b079238bfafc6062aa5715", "train220"
)
DEEP = Profile(
    "xxl-d12",
    3_200_000,
    1024,
    191_632_456,
    "b06296db4bb7a89785e23057802abd12e536f8fa",
    panel="train220",
    depth=12,
    batch=8,
    objective="relative",
    run="xxl-d12-relative-b8",
    world=8,
)
DXL = Profile(
    "dxl-mse-c8",
    3_200_000,
    736,
    96_005_032,
    "ebbaa3f0242a689e303987511f07820060db0086",
    panel="train220",
    depth=12,
    batch=8,
    run="dxl-mse",
    history=8,
    mlp_width=2656,
    world=4,
)
PROFILES = {p.key: p for p in (M, XL, XL_1M, XXL, DEEP, DXL)}
