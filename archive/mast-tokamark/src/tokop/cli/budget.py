"""Conservative wall-clock limits for one GPU, including interrupted invocations."""

import json
from time import monotonic

from tokop.run import save_json

TOTAL = 12 * 3600
PER_FIT = 2 * 3600


def atomic_json(path, value):
    tmp = path.with_suffix(".tmp")
    save_json(tmp, value)
    tmp.replace(path)


class Budget:
    """Check before each update and phase. Reserve a short interval on disk in case of a crash."""

    def __init__(self, path):
        self.path = path
        self.used = json.loads(path.read_text()) if path.exists() else {}
        self.key = "setup"
        self.start = self.next_flush = monotonic()

    def check(self):
        now = monotonic()
        elapsed = now - self.start
        remaining = TOTAL - sum(self.used.values()) - elapsed
        if self.key != "setup":
            remaining = min(remaining, PER_FIT - self.used.get(self.key, 0) - elapsed)
        if remaining <= 5:
            raise RuntimeError(f"GPU budget reached: {self.key}")
        if now >= self.next_flush:
            self.flush(reserve=min(30, remaining))

    def flush(self, reserve=0):
        now = monotonic()
        self.used[self.key] = self.used.get(self.key, 0) + now - self.start
        self.start = now
        self.next_flush = now + reserve
        atomic_json(self.path, {**self.used, self.key: self.used[self.key] + reserve})

    def select(self, key):
        self.flush()
        self.key = key
        self.check()

    def approve(self, estimates):
        self.flush()
        for key, seconds in estimates.items():
            if not (0 <= seconds <= PER_FIT - self.used.get(key, 0)):
                raise RuntimeError(
                    f"Projected overrun for {key}: {seconds:.0f}s remaining vs 2h cap including prior work"
                )
        total = sum(self.used.values()) + sum(estimates.values())
        if total > TOTAL:
            raise RuntimeError(
                f"Projected campaign {total / 3600:.2f}h exceeds 12h cap; reduce the sweep before starting"
            )
        self.check()
