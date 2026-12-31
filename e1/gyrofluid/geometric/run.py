"""Run the same frozen panel, supplying a separate static geometry packet."""

from gyrofluid.limiter import run

if __name__ == "__main__":
    raise SystemExit(run.main(geometric=True))
