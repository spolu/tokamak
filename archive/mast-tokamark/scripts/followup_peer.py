"""Second H100: run only the frozen past-only stage. Reject any divergence from the first host."""

import argparse

import torch
from filelock import FileLock
from followup_gpu import OUT, guard, settings, stage

from tokop.cli.budget import Budget
from tokop.data.full import load_data
from tokop.data.source import digest


def main(expected):
    plan, arms = settings()
    keys = plan["stages"]["past"]
    if not keys or any(arms[k][1]["protocol"] != "command_only" for k in keys):
        raise ValueError("Expected restricted inputs")
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.benchmark = True
    OUT.mkdir(parents=True, exist_ok=True)
    with FileLock(OUT / "campaign.lock", timeout=0):
        guard(plan, arms)
        if digest(OUT / "campaign.json") != expected:
            raise RuntimeError("Stage A and peer software, plan or hardware differ")
        budget = Budget(OUT / "budget-past.json")
        try:
            budget.check()
            print("Identical campaign fingerprint. Checking data.", flush=True)
            data = load_data()
            stage("past", keys, plan, arms, data, budget)
        finally:
            budget.flush()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("expected")
    main(parser.parse_args().expected)
