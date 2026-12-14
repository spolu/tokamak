import argparse
from pathlib import Path

import torch
import yaml

from tokop.data.windows import disjoint
from tokop.run import fit


def smoke(args):
    from tokop.data.manufactured import STATS, fixture
    from tokop.physics.balance import advance
    from tokop.physics.smoke import analytic_check

    state = torch.tensor([[2.0, 4.0], [1.0, 1.0]], dtype=torch.float64)
    new, limited = advance(state, state[:1], state * 0, state[0] * 0)
    torch.testing.assert_close(state.sum(0), new.sum(0))
    assert not limited and new[1, 0] > state[1, 0]

    analytic_check(Path("artifacts/manufactured"))
    sample = fixture()
    train, val = sample.take(slice(0, 10)), sample.take(slice(10, None))
    disjoint(train.shot_id, val.shot_id)
    cfg = yaml.safe_load(Path("configs/pilot.yaml").read_text())
    cfg.update(epochs=5, batch_size=10)
    fit(
        train,
        val,
        STATS,
        cfg,
        Path("artifacts/manufactured"),
        model_name="local",
        seed=17,
        device="cpu",
        cohort={"type": "manufactured", "split": "val"},
    )


def prepare(args):
    from tokop.data.full import prepare as prepare_data

    prepare_data()


def campaign(args):
    from tokop.cli.campaign import run

    run(args)


def main():
    parser = argparse.ArgumentParser(prog="tokop")
    parser.add_argument("--threads", type=int, default=4)
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("smoke")
    p.add_argument("--fixture", choices=["manufactured"], default="manufactured")
    p.add_argument("--device", choices=["cpu"], default="cpu")
    p.set_defaults(run=smoke)
    from tokop.cli.pilot import register

    register(commands)
    p = commands.add_parser("prepare", help="Prepare all train/validation shots for the full campaign")
    p.set_defaults(run=prepare)
    p = commands.add_parser("campaign", help="Profile, budget-check and run the full validation sweep")
    p.add_argument("--config", type=Path, default=Path("configs/h100.yaml"))
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="Offline CPU preflight only")
    mode.add_argument("--profile", action="store_true", help="Measure CUDA budget only")
    p.set_defaults(run=campaign)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    args.run(args)


if __name__ == "__main__":
    main()
