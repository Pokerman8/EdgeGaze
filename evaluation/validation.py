"""Predeclared head-only validation selector; never reads benchmark test.

Identity uses detection confidence and head IoU only. All annotated people form
the denominator; missed heads fail. For matched people, inside requires an
inside prediction and normalized argmax gaze L2 < .15, outside requires outside
probability >= .5. Auxiliary detections never enter validation GT.
"""
import math

import torch

from engine.core import register
from engine.misc import dist_utils


def cxcywh_to_xyxy(boxes):
    centers, wh = boxes[..., :2], boxes[..., 2:]
    return torch.cat((centers - wh / 2, centers + wh / 2), dim=-1)


def head_only_pairs(scores, predicted_boxes, target_boxes, iou_threshold=0.5, score_floor=0.001):
    """Stable score order, stable GT tie order; malformed boxes cannot match."""
    scores = scores.detach().cpu().reshape(-1)
    pred = cxcywh_to_xyxy(predicted_boxes.detach().cpu().float())
    gt = cxcywh_to_xyxy(target_boxes.detach().cpu().float())
    order = sorted(range(len(scores)), key=lambda i: (-float(scores[i]) if torch.isfinite(scores[i]) else math.inf, i))
    unused = set(range(len(gt)))
    pairs = []
    for pi in order:
        if not torch.isfinite(scores[pi]) or float(scores[pi]) < score_floor:
            continue
        if not torch.isfinite(pred[pi]).all() or not (pred[pi, 2:] > pred[pi, :2]).all():
            continue
        best_iou, best_gt = -1.0, None
        for gi in sorted(unused):
            if not torch.isfinite(gt[gi]).all() or not (gt[gi, 2:] > gt[gi, :2]).all():
                continue
            intersection = (torch.minimum(pred[pi, 2:], gt[gi, 2:]) - torch.maximum(pred[pi, :2], gt[gi, :2])).clamp_min(0).prod()
            union = (pred[pi, 2:] - pred[pi, :2]).prod() + (gt[gi, 2:] - gt[gi, :2]).prod() - intersection
            iou = float(intersection / union)
            if iou >= iou_threshold and iou > best_iou:
                best_iou, best_gt = iou, gi
        if best_gt is not None:
            pairs.append((pi, best_gt))
            unused.remove(best_gt)
    return pairs


def merge_records(shards):
    """DistributedSampler padding is counted once; divergent duplicates fail."""
    merged = {}
    for records in shards:
        for key, values in records.items():
            if key in merged and merged[key] != values:
                raise RuntimeError(f"Inconsistent duplicated validation image: {key}")
            merged[key] = values
    return merged


@register()
class HoldoutHeadOnlyValidation:
    def __init__(self, gaze_heatmap_size=64, iou_threshold=0.5,
                 gaze_distance_threshold=0.15, num_queries=20, score_floor=0.001):
        self.gaze_heatmap_size = int(gaze_heatmap_size)
        self.iou_threshold = float(iou_threshold)
        self.gaze_distance_threshold = float(gaze_distance_threshold)
        self.num_queries = int(num_queries)
        self.score_floor = float(score_floor)
        self.reset()

    def reset(self):
        self.records = {}

    reset_metrics = reset

    def set_epoch(self, epoch):
        pass

    @torch.no_grad()
    def __call__(self, outputs, targets):
        logits = outputs["pred_logits"].detach().cpu()
        boxes = outputs["pred_boxes"].detach().cpu()
        heatmaps = outputs["pred_gaze_heatmap"].detach().cpu()
        outside_logits = outputs["pred_gaze_watch_outside"].detach().cpu()
        for bi, target in enumerate(targets):
            if target["is_aux"].any():
                raise ValueError("Validation must contain only original annotated people")
            if logits.shape[-1] != 1 or logits.shape[1] != self.num_queries:
                raise ValueError("Unexpected validation detector shape")
            scores = logits[bi, :, 0].sigmoid()
            pairs = head_only_pairs(scores, boxes[bi], target["boxes"], self.iou_threshold, self.score_floor)
            outside = target["gaze_watch_outside"].detach().cpu().bool().flatten()
            n_inside = int((~outside).sum())
            record = {"gt": len(outside), "inside_gt": n_inside, "outside_gt": int(outside.sum()),
                      "matched": len(pairs), "success": 0, "inside_success": 0, "outside_success": 0,
                      "predictions": int((scores >= self.score_floor).sum()),
                      "unmatched_predictions": int((scores >= self.score_floor).sum()) - len(pairs)}
            for pi, gi in pairs:
                outside_finite = bool(torch.isfinite(outside_logits[bi, pi]).all())
                pred_outside = bool(outside_logits[bi, pi].sigmoid().item() >= 0.5)
                if outside[gi]:
                    success = outside_finite and pred_outside
                    record["outside_success"] += int(success)
                else:
                    hm = heatmaps[bi, pi].reshape(self.gaze_heatmap_size, self.gaze_heatmap_size)
                    valid = ~target["gaze_points_padding"][gi].detach().cpu().bool()
                    points = target["gaze_points"][gi].detach().cpu()[valid]
                    if not len(points) or not torch.isfinite(points).all():
                        raise ValueError("Inside validation target lacks a finite gaze point")
                    if not torch.isfinite(hm).all():
                        success = False
                    else:
                        peak = int(hm.reshape(-1).argmax())
                        pred_xy = torch.tensor([peak % self.gaze_heatmap_size, peak // self.gaze_heatmap_size]) / self.gaze_heatmap_size
                        success = outside_finite and (not pred_outside) and float(torch.linalg.vector_norm(pred_xy - points.mean(dim=0))) < self.gaze_distance_threshold
                    record["inside_success"] += int(success)
                record["success"] += int(success)
            key = str(target["path"]) if "path" in target else str(int(target["image_id"].item()))
            self.records = merge_records((self.records, {key: record}))

    def synchronize_between_processes(self):
        self.records = merge_records(dist_utils.all_gather(self.records))

    def accumulate(self):
        pass

    def get_metrics(self):
        fields = ("gt", "inside_gt", "outside_gt", "matched", "success", "inside_success", "outside_success", "predictions", "unmatched_predictions")
        totals = {key: sum(row[key] for row in self.records.values()) for key in fields}
        ratio = lambda a, b: totals[a] / totals[b] if totals[b] else 0.0
        return {"selection_score": ratio("success", "gt"),
                "selection_joint_success": ratio("success", "gt"),
                "total_gt": totals["gt"], "matched_heads": totals["matched"],
                "total_images": len(self.records), "head_recall": ratio("matched", "gt"),
                "inside_joint_success": ratio("inside_success", "inside_gt"),
                "outside_joint_success": ratio("outside_success", "outside_gt"),
                "validation_images": len(self.records), **{f"validation_{key}": value for key, value in totals.items()}}

    def summarize(self):
        print("Holdout validation head-only all-GT joint@0.15:", self.get_metrics(), flush=True)
