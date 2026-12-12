"""Train, predict and evaluate EGCA-SAM3 from one experiment configuration."""

import argparse
import json
from pathlib import Path

from .config import load_plan


def train_run(plan, output, resume):
    from .common import dump
    from .training import mine, prepare, resources, train

    output = output.resolve()
    shared, work = output / "cache", output / "checkpoints"
    plan_path = output / "plan.json"
    if resume:
        if not plan_path.is_file() or not (work / "last.pt").is_file():
            raise ValueError("A saved run and its last.pt checkpoint are required to resume")
        if json.loads(plan_path.read_text(encoding="utf-8")) != plan:
            raise ValueError("Resume with the original configuration and arguments")
    else:
        if output.exists():
            raise ValueError("Choose a new output directory")
        work.mkdir(parents=True)
        dump(plan_path, plan)
    res = resources(plan)
    if not resume:
        prepare(plan, res, shared)
        mine(plan, res, shared)
    train(plan, res, shared, work, "D", resume=resume)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    train = actions.add_parser("train", help="Adapt the SAM3 mask decoder")
    predict = actions.add_parser("predict", help="Generate scored predictions for a split")
    evaluate = actions.add_parser("evaluate", help="Evaluate a saved prediction cache")
    actions.add_parser("self-test", help="Check sampling and loss on synthetic data")
    for action in (train, predict):
        action.add_argument("--config", type=Path, default=Path("configs/experiments.yaml"))
        action.add_argument("--experiment", required=True)
        action.add_argument("--output", type=Path, required=True)
        action.add_argument("--seed", type=int, default=42)
        action.add_argument("--device", default="0")
        action.add_argument("--dry-run", action="store_true")
    train.add_argument("--epochs", type=int, default=40)
    train.add_argument("--resume", action="store_true")
    predict.add_argument("--decoder", type=Path, required=True)
    predict.add_argument("--split", choices=("val", "test"), default="test")
    predict.add_argument("--predict-only", action="store_true", help="Save the prediction cache for later evaluation")
    evaluate.add_argument("--spec", type=Path, required=True)
    args = parser.parse_args()
    if args.action == "self-test":
        from .checks import core_checks
        core_checks()
        return
    if args.action == "evaluate":
        from .inference import official
        official(json.loads(args.spec.read_text(encoding="utf-8")))
        return
    try:
        if getattr(args, "epochs", 40) < 1 or args.seed < 0:
            raise ValueError("Use a positive epoch budget and a nonnegative seed")
        plan = load_plan(args.config, args.experiment, args.seed, args.device, getattr(args, "epochs", 40))
        if args.dry_run:
            print(json.dumps(plan, indent=2))
            return
        for key in ("sam", "yolo", "data_yaml"):
            if key in plan and not Path(plan[key]).is_file():
                raise ValueError(f"Input file does not exist: {plan[key]}")
        if not Path(plan["dataset"]).is_dir():
            raise ValueError(f"Dataset directory does not exist: {plan['dataset']}")
        if args.action == "predict" and not args.decoder.is_file():
            raise ValueError(f"Decoder checkpoint does not exist: {args.decoder}")
    except (OSError, KeyError, TypeError, ValueError) as exc:
        parser.error(str(exc))

    import torch
    import ultralytics
    if ultralytics.__version__ != "8.4.33":
        parser.error("Training and prediction require Ultralytics 8.4.33")
    torch.set_num_threads(4)
    if args.action == "train":
        train_run(plan, args.output, args.resume)
    else:
        from .predict import predict_split
        predict_split(plan, args.decoder.resolve(), args.output.resolve(), args.split, args.predict_only)


if __name__ == "__main__":
    main()
