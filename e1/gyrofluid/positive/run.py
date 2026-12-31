"""Paired positive-stage panel. Same inputs; complete four-moment cohort first."""

from gyrofluid.limiter import run

if __name__ == "__main__":
    raise SystemExit(run.main(geometric=True, positive=True))
