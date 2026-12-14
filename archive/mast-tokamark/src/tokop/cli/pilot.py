from pathlib import Path

import numpy as np
import yaml

from tokop.data.tokamark import audit, prepared
from tokop.data.windows import ForecastInputs, disjoint
from tokop.metrics.scores import baseline
from tokop.run import evaluate, fit, inputs, load_model, predict, record

RUNS = Path("artifacts/runs")


def train(args):
    w, stats, cohort = prepared("train")
    val, _, _ = prepared("val")
    disjoint(w.shot_id, val.shot_id)
    if len(set(w.shot_id)) != args.train_shots:
        raise ValueError(f"Run audit --train-shots {args.train_shots} first; no automatic substitution")
    cfg = yaml.safe_load(args.config.read_text())
    if args.zero_actuators:
        cfg["zero_actuators"] = True
    suffix = "-zero" if cfg["zero_actuators"] else ""
    name = f"{args.model}-{args.train_shots}-{args.seed}-{cfg['protocol']}{suffix}"
    fit(
        w,
        val,
        stats,
        cfg,
        RUNS / name,
        model_name=args.model,
        seed=args.seed,
        device=args.device,
        cohort=cohort,
    )


def reference(args):
    w, stats, cohort = prepared(args.split)
    record(RUNS / args.model, w, baseline(w, stats, args.model), stats, cohort, args.model)


def validate(args):
    val, _, cohort = prepared(args.split)
    evaluate(args.checkpoint, val, args.device, args.checkpoint.parent / "reeval", cohort)


def forecast(args):
    with np.load(args.inputs, allow_pickle=False) as data:
        w = ForecastInputs.from_mapping(data)
    model, ckpt = load_model(args.checkpoint, args.device)
    cfg, stats = ckpt["config"], ckpt["stats"]
    pred = predict(model, inputs(w, stats, cfg), stats, cfg["batch_size"], args.device)
    if not np.isfinite(pred).all():
        raise ValueError("Non-finite forecast")
    args.output.parent.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(
        args.output,
        prediction=pred,
        t0=w.t0,
        profile_t=w.profile_t,
        lead_ms=np.arange(5, 51, 5),
        coords=w.channel_coords,
        protocol=cfg["protocol"],
        model=ckpt["model"],
    )
    print(f"{ckpt['model']} {cfg['protocol']}: {pred.shape} -> {args.output}")


def register(commands):
    p = commands.add_parser("audit")
    p.add_argument("--task", choices=["3-1"], default="3-1")
    p.add_argument("--split", choices=["temporal"], default="temporal")
    p.add_argument("--cache-limit-gb", type=float, default=50)
    p.add_argument("--train-shots", type=int, default=100)
    p.add_argument("--val-shots", type=int, default=16)
    p.set_defaults(run=lambda a: audit(a.train_shots, a.val_shots, a.cache_limit_gb))

    p = commands.add_parser("baseline")
    p.add_argument("--model", choices=["persistence", "mean"], required=True)
    p.add_argument("--split", choices=["val"], default="val")
    p.set_defaults(run=reference)

    p = commands.add_parser("train")
    p.add_argument("--config", type=Path, default=Path("configs/pilot.yaml"))
    p.add_argument("--model", choices=["local", "fno", "attention", "cnn_lstm"], required=True)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--train-shots", type=int, default=100)
    p.add_argument("--zero-actuators", action="store_true")
    p.add_argument("--seed", type=int, default=17)
    p.set_defaults(run=train)

    p = commands.add_parser("predict")
    p.add_argument("--inputs", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.set_defaults(run=forecast)

    p = commands.add_parser("evaluate")
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--split", choices=["val"], default="val")
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.set_defaults(run=validate)

    p = commands.add_parser("rescore", help="Expand pilot validation on CPU without refitting")
    p.add_argument("--val-shots", type=int, default=100)
    p.add_argument("--runs", type=Path, default=RUNS)
    p.set_defaults(run=rescore)

    p = commands.add_parser("scale", help="Run or resume the 1,000-shot CPU experiment")
    p.add_argument(
        "--jobs",
        type=int,
        choices=range(1, 6),
        default=1,
        help="Concurrent CPU fits; --threads applies per fit",
    )
    p.add_argument(
        "--ablations", action="store_true", help="Compare mixer controls to frozen 1,000-shot fits"
    )
    p.set_defaults(run=scale)

    p = commands.add_parser("report")
    p.add_argument("--runs", type=Path, default=RUNS)
    p.set_defaults(run=report)


def rescore(args):
    from tokop.cli.rescore import expand

    expand(args.runs, args.val_shots)


def scale(args):
    from tokop.cli.scale import run_sweep

    run_sweep(RUNS / "scale1000", jobs=args.jobs, ablations=args.ablations)


def report(args):
    from tokop.metrics.report import summarize

    summarize(args.runs)
