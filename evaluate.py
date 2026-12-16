"""Score one checkpoint under distinct, explicitly named evaluation protocols."""
import argparse
import json
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader, Subset

from edgegaze import CONFIGS, inference_model, model_options, query_options
from engine.gaze import dataset as datasets
from evaluation.detection import Evaluator, Protocol
from evaluation.paper import paper_evaluator, paper_result
from evaluation.records import predictions, target_record

DATASETS = {"gf": "gazefollow", "vat": "vat", "goo": "goo", "childplay": "childplay"}


def collate(samples):
    images, targets = zip(*samples)
    return torch.stack(images), list(targets)


def make_dataset(name, data_dir=None):
    config = yaml.safe_load((CONFIGS / "datasets" / f"{name}.yaml").read_text())
    if data_dir:
        config["data_dir"] = str(data_dir)
    return getattr(datasets, config.pop("type"))(**config)


def head_evaluator(dataset, cutoff):
    auc = {"goo": "grid", "childplay": "gaussian_tolerance"}.get(dataset, "pixel")
    return Evaluator(Protocol(ap_score_cutoff=cutoff, auc_protocols=(auc,),
                              include_hungarian_diagnostics=False))


def head_result(evaluator, protocol):
    metrics = evaluator.result()
    track = metrics["tracks"]["ap_candidates"]
    head_ap = track.pop("head_ap")
    pair_ap = track.pop("fixed_identity_pair_ap")
    result = {}
    if protocol in ("all", "head_only"):
        result["head_only"] = {**metrics["totals"], **track}
    if protocol in ("all", "strict_ap"):
        result["strict_ap"] = {"head_ap50": head_ap, "fixed_identity_pair_ap": pair_ap,
                               "head_ap50_95": metrics["head_ap50_95_all_points_global"]}
    return result


@torch.inference_mode()
def score(model, dataset, loader, args, queries):
    name = DATASETS[args.dataset]
    model.decoder.num_queries = queries
    paper = paper_evaluator(name) if args.protocol in ("all", "paper") else None
    detection = head_evaluator(name, args.score_floor) if args.protocol != "paper" else None
    count = 0
    for images, targets in loader:
        raw = model(images.to(args.device))
        outputs = {key: raw[key].float().cpu() for key in
                   ("pred_logits", "pred_boxes", "pred_gaze_heatmap", "pred_gaze_watch_outside")}
        if outputs["pred_boxes"].shape[1] != queries:
            raise RuntimeError("Unexpected query count")
        if detection:
            for target, rows in zip(targets, predictions(outputs), strict=True):
                record = target_record(target, dataset)
                record["predictions"] = rows
                detection.update(record)
        if paper:
            paper._update_gazehta_metrics(outputs, targets)
        count += len(targets)
    if not count or count != len(loader.dataset):
        raise RuntimeError("Incomplete or empty evaluation")
    result = {"images": count, "queries": queries, "dataset": name,
              "partial": count != len(dataset), "model": args.model, "ablation": args.ablation}
    if paper:
        result["paper"] = paper_result(paper, name)
    if detection:
        result["head_score_floor"] = args.score_floor
        result.update(head_result(detection, args.protocol))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    model_options(parser)
    query_options(parser, sweep=True)
    parser.add_argument("--dataset", choices=DATASETS, default="gf")
    parser.add_argument("--protocol", choices=("paper", "head_only", "strict_ap", "all"), default="all")
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--limit", type=int, help="Smoke test only; restrict the number of images")
    parser.add_argument("--score-floor", type=float, default=0.001)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.batch_size < 1 or args.workers < 0 or (args.limit is not None and args.limit < 1):
        parser.error("Expected a positive batch size and limit, and nonnegative workers")
    if not 0 <= args.score_floor <= 0.5:
        parser.error("Choose a score floor between 0 and the deployment threshold (0.5)")
    dataset = make_dataset(args.dataset, args.data_dir)
    selected = dataset if args.limit is None else Subset(dataset, range(min(len(dataset), args.limit)))
    loader = DataLoader(selected, batch_size=args.batch_size, num_workers=args.workers, collate_fn=collate)
    model = inference_model(args)
    results = [score(model, dataset, loader, args, queries) for queries in args.num_queries]
    report = json.dumps(results, indent=2, allow_nan=False)
    print(report)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(report + "\n")


if __name__ == "__main__":
    main()
