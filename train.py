"""Train on GazeFollow or fine-tune on VideoAttentionTarget."""
import argparse
import json
from pathlib import Path

import yaml

from edgegaze import CONFIGS, PRIORS, config_for, initialize_paired, load_weights, model_options
from engine.gaze import holdout
from engine.misc import dist_utils
from engine.solver import GazeSolver
from evaluation import validation


def training_config(args):
    settings = yaml.safe_load((CONFIGS / "training" / f"{args.dataset}.yaml").read_text())
    if args.dataset == "vat" and not args.resume and not args.init:
        raise ValueError("VAT fine-tuning requires --init pointing to the selected GF checkpoint")
    if args.dataset == "vat" or args.resume:
        settings.update(tuning_policy=None, tuning=None, tuning_expected_sha256=None)
    elif args.init:
        settings["tuning"] = str(args.init)
    for key in ("train_dataloader", "val_dataloader"):
        loader = settings[key]
        dataset = loader["dataset"]
        if args.data_dir:
            dataset["data_dir"] = str(args.data_dir)
        if args.split:
            dataset["split_manifest"] = str(args.split)
        if not Path(dataset["split_manifest"]).is_file():
            raise FileNotFoundError("Prepare the holdout first; see docs/training.md")
        if args.workers is not None:
            loader["num_workers"] = args.workers
        if args.batch_size:
            loader["total_batch_size"] = args.batch_size
    manifest = Path(settings["train_dataloader"]["dataset"]["split_manifest"])
    split = json.loads(manifest.read_text())
    if split.get("validation_source", {}).get("selection") == "last" and args.selection != "last":
        raise ValueError("Use --selection last with the fixed-schedule comparison split")
    if args.epochs:
        settings["epochs"] = args.epochs
    if args.selection == "last":
        settings["best_metric"] = "disabled"
    settings.update(device=args.device, seed=args.seed, selection=args.selection,
                    output_dir=str(args.output), resume=str(args.resume) if args.resume else None)
    return config_for(args.model, args.ablation, args.priors, **settings)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    model_options(parser, training=True)
    parser.add_argument("--dataset", choices=("gf", "vat"), default="gf")
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--split", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--selection", choices=("validation", "last"), default="validation")
    parser.add_argument("--priors", nargs="*", choices=PRIORS)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int, help="Global batch size")
    parser.add_argument("--workers", type=int)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--init", type=Path, help="GF: pretrained detector. VAT: selected GF EMA.")
    source.add_argument("--resume", type=Path)
    args = parser.parse_args()
    if not args.resume and any((args.output / file).exists() for file in ("last.pth", "best.pth", "metrics.jsonl")):
        parser.error("Use a fresh output directory or --resume")
    if any(value is not None and value <= 0 for value in (args.batch_size, args.epochs)):
        parser.error("Batch size and epochs must be positive")
    dist_utils.setup_distributed(seed=args.seed)
    cfg = training_config(args)
    if args.dataset == "vat" and not args.resume:
        load_weights(cfg.model, args.init, require_ema=True, ablation=args.ablation)
    elif args.ablation in ("query_only", "separate_heads") and not args.resume:
        initialize_paired(cfg, args.model)
    GazeSolver(cfg).fit()


if __name__ == "__main__":
    main()
