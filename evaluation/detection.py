"""Detection-first, one-to-one gaze evaluation, independent of model code.

This is an explicitly defined new protocol, not a drop-in reproduction of a
published benchmark's mAP. Identity is fixed using head IoU and detection score
*before* inspecting any gaze or in/out label. The continuous AP below is global
over the dataset, uses a precision envelope, and aggregates tied score groups.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Iterable, Mapping, Sequence

import numpy as np

PROTOCOL_VERSION = "edgegaze-detection-first-v2-invalid-geometry-fp"


@dataclass(frozen=True)
class Protocol:
    head_iou: float = 0.5
    gaze_l2: float = 0.15
    inside_threshold: float = 0.5
    ap_score_cutoff: float = 0.0
    deployment_score_threshold: float = 0.5
    ignore_iou: float = 0.5
    ignore_mode: bool = False
    auc_protocols: tuple[str, ...] = ("pixel",)
    gaussian_sigma: int = 3
    grid_size: int = 5
    head_ap_iou_thresholds: tuple[float, ...] = tuple(round(x, 2) for x in np.arange(0.5, 1.0, 0.05))
    include_hungarian_diagnostics: bool = True

    def __post_init__(self):
        for name in ("head_iou", "inside_threshold", "ap_score_cutoff",
                     "deployment_score_threshold", "ignore_iou"):
            if not 0 <= getattr(self, name) <= 1:
                raise ValueError(f"{name} must be in [0, 1]")
        if self.deployment_score_threshold < self.ap_score_cutoff:
            raise ValueError("deployment threshold must be >= AP cutoff")
        if self.gaze_l2 <= 0:
            raise ValueError("gaze_l2 must be positive")
        if any(p not in ("pixel", "grid", "gaussian_tolerance") for p in self.auc_protocols):
            raise ValueError("unknown AUC protocol")
        if any(not 0 < x <= 1 for x in self.head_ap_iou_thresholds):
            raise ValueError("head AP IoUs must be in (0, 1]")


def box_iou(boxes1, boxes2):
    a = np.asarray(boxes1, dtype=np.float64).reshape(-1, 4)
    b = np.asarray(boxes2, dtype=np.float64).reshape(-1, 4)
    valid_a = np.isfinite(a).all(axis=1) & (a[:, 2:] > a[:, :2]).all(axis=1)
    valid_b = np.isfinite(b).all(axis=1) & (b[:, 2:] > b[:, :2]).all(axis=1)
    # Invalid predictions retain their score/FP event but have no geometric
    # association. Do not swap corners, clip into a valid box, or drop them.
    a = np.where(valid_a[:, None], a, 0.0)
    b = np.where(valid_b[:, None], b, 0.0)
    wh = np.maximum(np.minimum(a[:, None, 2:], b[None, :, 2:])
                    - np.maximum(a[:, None, :2], b[None, :, :2]), 0)
    inter = wh.prod(axis=-1)
    area_a = np.maximum(a[:, 2:] - a[:, :2], 0).prod(axis=1)
    area_b = np.maximum(b[:, 2:] - b[:, :2], 0).prod(axis=1)
    union = area_a[:, None] + area_b[None, :] - inter
    result = np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)
    return np.where(valid_a[:, None] & valid_b[None, :], result, 0.0)


def _giou(a, b):
    iou = box_iou(a, b)
    a, b = np.asarray(a), np.asarray(b)
    inter = np.maximum(np.minimum(a[:, None, 2:], b[None, :, 2:])
                       - np.maximum(a[:, None, :2], b[None, :, :2]), 0).prod(axis=-1)
    union = ((a[:, 2:] - a[:, :2]).prod(axis=1)[:, None]
             + (b[:, 2:] - b[:, :2]).prod(axis=1)[None, :] - inter)
    enclosing = np.maximum(np.maximum(a[:, None, 2:], b[None, :, 2:])
                           - np.minimum(a[:, None, :2], b[None, :, :2]), 0).prod(axis=-1)
    return iou - np.divide(enclosing - union, enclosing,
                           out=np.zeros_like(iou), where=enclosing > 0)


def _cxcywh(boxes):
    boxes = np.asarray(boxes)
    return np.concatenate(((boxes[:, :2] + boxes[:, 2:]) / 2,
                           boxes[:, 2:] - boxes[:, :2]), axis=-1)


def score_iou_association(ious, scores, threshold, candidate_indices=None):
    """Return prediction->GT index or -1; gaze labels are not accepted here.

    Scores descend; ties retain original query order. A wrong-gaze detection
    still consumes its head identity, so a lower-scored duplicate cannot repair
    that person's gaze prediction.
    """
    ious, scores = np.asarray(ious), np.asarray(scores)
    indices = np.arange(len(scores)) if candidate_indices is None else np.asarray(candidate_indices)
    order = indices[np.argsort(-scores[indices], kind="stable")]
    result = np.full(len(scores), -1, dtype=np.int64)
    used = np.zeros(ious.shape[1], dtype=bool)
    for p in order:
        available = np.flatnonzero(~used & (ious[p] >= threshold))
        if len(available):
            g = available[np.argmax(ious[p, available])]
            result[p] = g
            used[g] = True
    return result


def global_ap(events: Sequence[tuple[float, bool]], n_gt: int):
    """All-points envelope AP and 101-point AP; equal scores form one group.

    Extra predictions enter FP counts even when they occur after full recall
    (in which case interpolated AP can legitimately remain unchanged).
    """
    if n_gt < 0:
        raise ValueError("negative GT count")
    if not n_gt:
        return {"ap_all_points": None, "ap_101_points": None,
                "true_positives": 0, "false_positives": len(events),
                "gt_count": 0, "recall": None, "precision": 0.0 if events else None}
    if not events:
        return {"ap_all_points": 0.0, "ap_101_points": 0.0,
                "true_positives": 0, "false_positives": 0,
                "gt_count": n_gt, "recall": 0.0, "precision": None}
    scores = np.asarray([e[0] for e in events], dtype=np.float64)
    hits = np.asarray([e[1] for e in events], dtype=np.int64)
    order = np.argsort(-scores, kind="stable")
    scores, hits = scores[order], hits[order]
    end = np.r_[np.flatnonzero(scores[:-1] != scores[1:]), len(scores) - 1]
    tp = np.cumsum(hits)[end]
    if tp[-1] > n_gt:
        raise AssertionError("one-to-one invariant violated: TP > GT")
    precision, recall = tp / (end + 1), tp / n_gt
    r = np.r_[0.0, recall, 1.0]
    p = np.r_[0.0, precision, 0.0]
    p = np.maximum.accumulate(p[::-1])[::-1]
    changed = np.flatnonzero(r[1:] != r[:-1])
    ap = float(np.sum((r[changed + 1] - r[changed]) * p[changed + 1]))
    ap101 = float(np.mean([p[np.flatnonzero(r >= t)[0]] for t in np.linspace(0, 1, 101)]))
    return {"ap_all_points": ap, "ap_101_points": ap101,
            "true_positives": int(tp[-1]), "false_positives": int(len(events) - tp[-1]),
            "gt_count": n_gt, "recall": float(recall[-1]),
            "precision": float(precision[-1])}


def binary_auc(values, labels):
    """Exact Mann-Whitney AUC, with half credit for tied positive/negative scores."""
    values, labels = np.asarray(values).ravel(), np.asarray(labels, dtype=bool).ravel()
    if values.shape != labels.shape or not np.isfinite(values).all():
        raise ValueError("invalid AUC inputs")
    positives, negatives = values[labels], values[~labels]
    if not len(positives) or not len(negatives):
        return None
    # Native-pixel GF has at most 20 positive pixels; this avoids sorting an
    # entire megapixel image once for every matched person's heatmap.
    if len(positives) <= 32:
        wins = sum(np.count_nonzero(negatives < x) + 0.5 * np.count_nonzero(negatives == x)
                   for x in positives)
        return float(wins / (len(positives) * len(negatives)))
    from scipy.stats import rankdata
    ranks = rankdata(values, method="average")
    return float((ranks[labels].sum() - len(positives) * (len(positives) + 1) / 2)
                 / (len(positives) * len(negatives)))


def gaze_peak(prediction):
    if "gaze_heatmap" in prediction:
        heatmap = np.asarray(prediction["gaze_heatmap"])
        if heatmap.ndim != 2 or not heatmap.size or not np.isfinite(heatmap).all():
            raise ValueError("gaze_heatmap must be a finite, nonempty 2D array")
        row, col = np.unravel_index(np.argmax(heatmap), heatmap.shape)
        return np.array([col / heatmap.shape[1], row / heatmap.shape[0]])
    xy = np.asarray(prediction["gaze_xy"], dtype=np.float64)
    if xy.shape != (2,) or not np.isfinite(xy).all():
        raise ValueError("invalid gaze_xy")
    return xy


def _resize(heatmap, size, antialias=False):
    import torch
    import torch.nn.functional as F
    tensor = torch.as_tensor(np.asarray(heatmap), dtype=torch.float32)
    return F.interpolate(tensor[None, None], size=size, mode="bilinear",
                         align_corners=False, antialias=antialias)[0, 0].numpy()


def heatmap_auc(heatmap, points, image_size, protocol, config):
    points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if not len(points):
        return None
    if protocol == "pixel":
        w, h = map(int, image_size)
        prediction = _resize(heatmap, (h, w), antialias=True)
        target = np.zeros((h, w), dtype=bool)
        for x, y in points:
            target[min(int(y * h), h - 1), min(int(x * w), w - 1)] = True
    elif protocol == "grid":
        size = config.grid_size
        prediction = _resize(heatmap, (size, size))
        target = np.zeros((size, size), dtype=bool)
        for x, y in points:
            target[min(int(y * size), size - 1), min(int(x * size), size - 1)] = True
    elif protocol == "gaussian_tolerance":
        prediction = np.asarray(heatmap)
        h, w = prediction.shape
        target = np.zeros((h, w), dtype=bool)
        sigma = config.gaussian_sigma
        for x, y in points:
            # This reproduces the support of the official Chong Gaussian > 0
            # map, including int() truncation (not floor()) near borders.
            left, top = int(x * w - 3 * sigma), int(y * h - 3 * sigma)
            right, bottom = int(x * w + 3 * sigma + 1), int(y * h + 3 * sigma + 1)
            target[max(top, 0):min(bottom, h), max(left, 0):min(right, w)] = True
    else:
        raise ValueError(protocol)
    return binary_auc(prediction, target)


def _safe_div(a, b):
    return float(a / b) if b else None


class _Conditional:
    def __init__(self, config):
        self.config = config
        self.n = 0
        self.l2_sum = self.min_l2_sum = 0.0
        self.auc_sum = {name: 0.0 for name in config.auc_protocols}
        self.auc_n = {name: 0 for name in config.auc_protocols}
        self.outside_scores, self.outside_labels = [], []

    def add(self, data):
        if "l2" in data:
            self.n += 1
            self.l2_sum += data["l2"]
            self.min_l2_sum += data["min_l2"]
            for name, value in data["auc"].items():
                if value is not None:
                    self.auc_sum[name] += value
                    self.auc_n[name] += 1
        if "outside_score" in data:
            self.outside_scores.append(data["outside_score"])
            self.outside_labels.append(data["outside_label"])

    def result(self, n_inside):
        outside_events = list(zip(self.outside_scores, self.outside_labels))
        return {"matched_inside_count": self.n, "inside_gt_count": n_inside,
                "inside_coverage": _safe_div(self.n, n_inside),
                "distance_to_mean_gt": _safe_div(self.l2_sum, self.n),
                "minimum_distance_to_gt": _safe_div(self.min_l2_sum, self.n),
                "auc": {name: {"value": _safe_div(self.auc_sum[name], self.auc_n[name]),
                                "matched_count": self.auc_n[name]}
                        for name in self.config.auc_protocols},
                "outside_ap_conditional": global_ap(outside_events, sum(self.outside_labels)),
                "outside_labelled_matched_count": len(self.outside_labels)}


class _Track:
    def __init__(self, config):
        self.config = config
        self.head_events, self.pair_events = [], []
        self.conditional = _Conditional(config)
        self.counts = {k: 0 for k in ("predictions", "heads_matched", "gaze_pairs_matched",
                      "pair_successes", "inside_joint_successes", "outside_joint_successes",
                      "inout_joint_correct", "duplicate_predictions", "extra_predictions",
                      "ignored_predictions", "pair_unscorable_predictions",
                      "invalid_geometry_predictions", "nonfinite_box_predictions",
                      "negative_extent_predictions", "zero_extent_predictions")}

    def result(self, n_head, n_pairs, n_inside, n_outside, n_inout):
        result = dict(self.counts)
        result.update({"heads_missed": n_head - self.counts["heads_matched"],
                       "gaze_pairs_missed": n_pairs - self.counts["gaze_pairs_matched"],
                       "head_recall": _safe_div(self.counts["heads_matched"], n_head),
                       "pair_success_recall": _safe_div(self.counts["pair_successes"], n_pairs),
                       "inside_joint_success_recall": _safe_div(self.counts["inside_joint_successes"], n_inside),
                       "outside_joint_success_recall": _safe_div(self.counts["outside_joint_successes"], n_outside),
                       "inout_joint_accuracy": _safe_div(self.counts["inout_joint_correct"], n_inout),
                       "head_ap": global_ap(self.head_events, n_head),
                       "fixed_identity_pair_ap": global_ap(self.pair_events, n_pairs),
                       "conditional_gaze": self.conditional.result(n_inside)})
        return result


class Evaluator:
    """Streaming accumulator. Instances consume a cache once; no GPU required."""

    def __init__(self, config=Protocol(), keep_per_image=False):
        self.config = config
        self.tracks = {"ap_candidates": _Track(config), "deployment": _Track(config)}
        self.head_events = {float(iou): [] for iou in config.head_ap_iou_thresholds}
        self.totals = {key: 0 for key in ("images", "heads_annotated", "gaze_inside_annotated",
                       "gaze_outside_annotated", "gaze_pairs_annotated", "inout_annotated",
                       "predictions_raw", "targets_aux_excluded_from_official_gt", "ignore_boxes",
                       "invalid_geometry_predictions_raw", "nonfinite_box_predictions_raw",
                       "negative_extent_predictions_raw", "zero_extent_predictions_raw")}
        self.per_image = [] if keep_per_image else None
        self.image_ids = set()
        self.diagnostics = {}
        if config.include_hungarian_diagnostics:
            for name in ("gaze100_out5", "gaze0_out5", "gaze100_out0", "gaze0_out0",
                         "head_only_iou_gated"):
                self.diagnostics[name] = {"assigned": 0, "head_iou_valid": 0,
                    "historical_pair_hits": 0, "joint_successes": 0,
                    "conditional_assigned": _Conditional(config),
                    "conditional_head_iou_valid": _Conditional(config)}

    def update(self, record: Mapping):
        config = self.config
        image_id = str(record["image_id"])
        if image_id in self.image_ids:
            raise ValueError(f"duplicate image_id {image_id}; distributed duplicates must be removed explicitly")
        self.image_ids.add(image_id)
        predictions = list(record["predictions"])
        all_targets = list(record["targets"])
        # Pseudo heads cannot silently become official detection ground truth.
        # Exporters mark genuine, unscored annotated heads head_valid=True.
        targets = [t for t in all_targets if t.get("head_valid", not t.get("is_aux", False))]
        boxes_p = np.asarray([p["bbox_xyxy"] for p in predictions], dtype=float).reshape(-1, 4)
        boxes_t = np.asarray([t["bbox_xyxy"] for t in targets], dtype=float).reshape(-1, 4)
        scores = np.asarray([p["score"] for p in predictions], dtype=float)
        ignore_boxes = np.asarray(record.get("ignore_boxes", []), dtype=float).reshape(-1, 4)
        finite_p = np.isfinite(boxes_p).all(axis=1)
        negative_p = finite_p & (boxes_p[:, 2:] < boxes_p[:, :2]).any(axis=1)
        zero_p = finite_p & ~negative_p & (boxes_p[:, 2:] == boxes_p[:, :2]).any(axis=1)
        valid_p = finite_p & ~negative_p & ~zero_p
        for name, boxes in (("target", boxes_t), ("ignore", ignore_boxes)):
            if not np.isfinite(boxes).all() or (boxes[:, 2:] < boxes[:, :2]).any():
                raise ValueError(f"invalid {name} XYXY boxes in {image_id}")
        if not np.isfinite(scores).all() or ((scores < 0) | (scores > 1)).any():
            raise ValueError("detection scores must be finite probabilities")
        for target in targets:
            points = np.asarray(target.get("gaze_points", []), dtype=float).reshape(-1, 2)
            if not np.isfinite(points).all() or ((points < 0) | (points > 1)).any():
                raise ValueError("gaze points must be valid normalized coordinates, padding removed")
            if target.get("gaze_valid", False) and (not target["inside"] or not len(points)):
                raise ValueError("gaze_valid requires inside=True and nonempty gaze_points")
        inside = np.asarray([bool(t.get("inside", True) and t.get("gaze_valid", False)) for t in targets], dtype=bool)
        outside = np.asarray([bool(not t.get("inside", True) and t.get("outside_valid", False)) for t in targets], dtype=bool)
        scorable = inside | outside
        ious = box_iou(boxes_p, boxes_t)
        ignore_ious = box_iou(boxes_p, ignore_boxes)
        n_head, n_inside, n_outside = len(targets), int(inside.sum()), int(outside.sum())
        self.totals["images"] += 1
        self.totals["heads_annotated"] += n_head
        self.totals["gaze_inside_annotated"] += n_inside
        self.totals["gaze_outside_annotated"] += n_outside
        self.totals["gaze_pairs_annotated"] += n_inside + n_outside
        self.totals["inout_annotated"] += sum(t.get("outside_valid", False) for t in targets)
        self.totals["predictions_raw"] += len(predictions)
        self.totals["targets_aux_excluded_from_official_gt"] += len(all_targets) - n_head
        self.totals["ignore_boxes"] += len(ignore_boxes)
        self.totals["invalid_geometry_predictions_raw"] += int((~valid_p).sum())
        self.totals["nonfinite_box_predictions_raw"] += int((~finite_p).sum())
        self.totals["negative_extent_predictions_raw"] += int(negative_p.sum())
        self.totals["zero_extent_predictions_raw"] += int(zero_p.sum())
        memo = {}

        def pair_data(p, g):
            key = (int(p), int(g))
            if key in memo:
                return memo[key]
            pred, target = predictions[p], targets[g]
            data = {"joint_success": False, "historical_hit": False}
            inout_correct = None
            if target.get("outside_valid", False):
                prob_inside = float(pred["inout_score"])
                if not np.isfinite(prob_inside) or not 0 <= prob_inside <= 1:
                    raise ValueError("inout_score must be finite p_inside in [0,1]")
                inout_correct = (prob_inside >= config.inside_threshold) == bool(target["inside"])
                data.update(outside_score=1 - prob_inside,
                            outside_label=not bool(target["inside"]), inout_correct=inout_correct)
            if inside[g]:
                peak = gaze_peak(pred)
                points = np.asarray(target["gaze_points"], dtype=float).reshape(-1, 2)
                l2 = float(np.linalg.norm(peak - points.mean(axis=0)))
                data.update(l2=l2, min_l2=float(np.linalg.norm(peak - points, axis=1).min()), auc={})
                if config.auc_protocols and "gaze_heatmap" not in pred:
                    raise ValueError("AUC requested but cached prediction has no gaze_heatmap")
                for name in config.auc_protocols:
                    data["auc"][name] = heatmap_auc(pred["gaze_heatmap"], points,
                        record.get("image_size"), name, config)
                data["historical_hit"] = l2 < config.gaze_l2
                data["joint_success"] = data["historical_hit"] and inout_correct is not False
            elif outside[g]:
                # Historical pair-hit skipped predicted in/out entirely.
                data["historical_hit"] = True
                data["joint_success"] = bool(inout_correct)
            memo[key] = data
            return data

        per_image = {"image_id": image_id, "heads_annotated": n_head,
                     "gaze_inside_annotated": n_inside, "gaze_outside_annotated": n_outside}
        ap_candidates = np.flatnonzero(scores >= config.ap_score_cutoff)
        for name, track in self.tracks.items():
            threshold = config.ap_score_cutoff if name == "ap_candidates" else config.deployment_score_threshold
            candidates = np.flatnonzero(scores >= threshold)
            assignment = score_iou_association(ious, scores, config.head_iou, candidates[valid_p[candidates]])
            before = dict(track.counts)
            for p in candidates:
                track.counts["predictions"] += 1
                track.counts["invalid_geometry_predictions"] += int(not valid_p[p])
                track.counts["nonfinite_box_predictions"] += int(not finite_p[p])
                track.counts["negative_extent_predictions"] += int(negative_p[p])
                track.counts["zero_extent_predictions"] += int(zero_p[p])
                g = assignment[p]
                overlaps_head = bool(valid_p[p] and np.any(ious[p] >= config.head_iou))
                overlaps_scored = bool(valid_p[p] and np.any(ious[p, scorable] >= config.head_iou))
                overlaps_unscored = bool(valid_p[p] and np.any(ious[p, ~scorable] >= config.head_iou))
                ignored = (valid_p[p] and g < 0 and not overlaps_head and config.ignore_mode
                           and bool(np.any(ignore_ious[p] >= config.ignore_iou)))
                if ignored:
                    track.counts["ignored_predictions"] += 1
                    continue
                track.head_events.append((scores[p], g >= 0))
                if g >= 0:
                    track.counts["heads_matched"] += 1
                    data = pair_data(p, g)
                    track.conditional.add(data)
                    track.counts["inout_joint_correct"] += int(data.get("inout_correct", False))
                    if scorable[g]:
                        track.counts["gaze_pairs_matched"] += 1
                        hit = bool(data["joint_success"])
                        track.pair_events.append((scores[p], hit))
                        track.counts["pair_successes"] += int(hit)
                        track.counts["inside_joint_successes"] += int(hit and inside[g])
                        track.counts["outside_joint_successes"] += int(hit and outside[g])
                    else:
                        track.counts["pair_unscorable_predictions"] += 1
                else:
                    track.counts["duplicate_predictions" if overlaps_head else "extra_predictions"] += 1
                    # Explicitly annotated heads lacking gaze are detection GT
                    # but not gaze GT. Never let them erase a scored duplicate.
                    if overlaps_unscored and not overlaps_scored:
                        track.counts["pair_unscorable_predictions"] += 1
                    else:
                        track.pair_events.append((scores[p], False))
            if self.per_image is not None:
                per_image[name] = {k: track.counts[k] - before[k] for k in before}

        for threshold, events in self.head_events.items():
            assignment = score_iou_association(ious, scores, threshold, ap_candidates[valid_p[ap_candidates]])
            for p in ap_candidates:
                overlaps = bool(valid_p[p] and np.any(ious[p] >= threshold))
                ignored = (valid_p[p] and assignment[p] < 0 and not overlaps and config.ignore_mode
                           and bool(np.any(ignore_ious[p] >= config.ignore_iou)))
                if not ignored:
                    events.append((scores[p], assignment[p] >= 0))
        if self.diagnostics:
            self._diagnostics(predictions, targets, boxes_p, boxes_t, scores, scorable,
                              ious, ap_candidates[valid_p[ap_candidates]], pair_data)
        if self.per_image is not None:
            self.per_image.append(per_image)

    def _diagnostics(self, predictions, targets, boxes_p, boxes_t, scores,
                     scorable, ious, candidates, pair_data):
        from scipy.optimize import linear_sum_assignment
        config = self.config
        gt = np.flatnonzero(scorable)
        if not len(candidates) or not len(gt):
            return
        # Local main configuration: alpha=.25,gamma=2,class=2,bbox=5,GIoU=2.
        # Match the current Torch matcher, including its +1e-8 log guards;
        # deliberately do not substitute logit-softplus costs here.
        cls = (0.25 * (1 - scores[candidates]) ** 2 * -np.log(scores[candidates] + 1e-8)
               - 0.75 * scores[candidates] ** 2 * -np.log(1 - scores[candidates] + 1e-8))[:, None]
        bbox = np.abs(_cxcywh(boxes_p[candidates])[:, None]
                      - _cxcywh(boxes_t[gt])[None]).sum(axis=-1)
        base = 2 * cls + 5 * bbox - 2 * _giou(boxes_p[candidates], boxes_t[gt])
        gaze_cost, out_cost = np.zeros_like(base), np.zeros_like(base)
        peaks = np.asarray([gaze_peak(predictions[p]) for p in candidates])
        for col, g in enumerate(gt):
            target = targets[g]
            if target.get("gaze_valid", False):
                gaze_cost[:, col] = np.linalg.norm(peaks - np.mean(target["gaze_points"], axis=0), axis=1)
            if target.get("outside_valid", False):
                y = float(not target["inside"])
                for row, p in enumerate(candidates):
                    if "outside_logit" in predictions[p]:
                        logit = float(predictions[p]["outside_logit"])
                        out_cost[row, col] = max(logit, 0) - logit * y + np.log1p(np.exp(-abs(logit)))
                    else:
                        prob = np.clip(1 - float(predictions[p]["inout_score"]), 1e-8, 1 - 1e-8)
                        out_cost[row, col] = -y * np.log(prob) - (1 - y) * np.log1p(-prob)
        assignments = {}
        for gaze, out in ((100, 5), (0, 5), (100, 0), (0, 0)):
            row, col = linear_sum_assignment(base + gaze * gaze_cost + out * out_cost)
            assignments[f"gaze{gaze}_out{out}"] = [(candidates[r], gt[c]) for r, c in zip(row, col)]
        # Dummy unmatched columns and a strict invalid-edge penalty prevent
        # geometrically wrong forced assignments. This is a diagnostic only.
        valid = ious[np.ix_(candidates, gt)] >= config.head_iou
        geometry_cost = 5 * bbox - 2 * _giou(boxes_p[candidates], boxes_t[gt])
        real_cost = np.where(valid, geometry_cost, 1e9)
        # Each row has a private dummy; cost is greater than every valid edge,
        # so maximum feasible cardinality is preferred before geometric cost.
        bound = 1 + np.max(np.abs(geometry_cost))
        dummy_cost = bound * (len(candidates) + len(gt) + 1)
        dummy = np.full((len(candidates), len(candidates)), dummy_cost)
        row, col = linear_sum_assignment(np.concatenate([real_cost, dummy], axis=1))
        assignments["head_only_iou_gated"] = [(candidates[r], gt[c]) for r, c in zip(row, col)
                                                if c < len(gt) and valid[r, c]]
        for name, pairs in assignments.items():
            stats = self.diagnostics[name]
            for p, g in pairs:
                data = pair_data(p, g)
                stats["assigned"] += 1
                stats["conditional_assigned"].add(data)
                # Keep > .5 for the old hit-rate reproduction, >= .5 for new
                # IoU-gated diagnostics; the distinction is documented.
                stats["historical_pair_hits"] += int(ious[p, g] > config.head_iou and data["historical_hit"])
                if ious[p, g] >= config.head_iou:
                    stats["head_iou_valid"] += 1
                    stats["joint_successes"] += int(data["joint_success"])
                    stats["conditional_head_iou_valid"].add(data)

    def result(self):
        t = self.totals
        n_head, n_inside = t["heads_annotated"], t["gaze_inside_annotated"]
        n_pairs, n_outside = t["gaze_pairs_annotated"], t["gaze_outside_annotated"]
        result = {"protocol_version": PROTOCOL_VERSION, "protocol": asdict(self.config),
                  "invalid_prediction_geometry_policy": {
                      "main": "Retain confidence-ranked FP; no association, ignore, corner sorting or clipping",
                      "diagnostics": "Hungarian assignment uses finite positive-extent candidates only; not exact legacy reproduction on malformed raw outputs",
                      "diagnostic_candidates_excluded": self.tracks["ap_candidates"].counts["invalid_geometry_predictions"]},
                  "totals": dict(t), "tracks": {name: track.result(n_head, n_pairs, n_inside,
                      n_outside, t["inout_annotated"]) for name, track in self.tracks.items()}}
        aps = {f"{iou:.2f}": global_ap(events, n_head) for iou, events in self.head_events.items()}
        vals = [x["ap_all_points"] for x in aps.values() if x["ap_all_points"] is not None]
        result["head_ap_by_iou_global"] = aps
        result["head_ap50_95_all_points_global"] = float(np.mean(vals)) if vals else None
        result["hungarian_diagnostics"] = {}
        for name, stats in self.diagnostics.items():
            result["hungarian_diagnostics"][name] = {
                "candidate_geometry_policy": "finite_positive_extent_only",
                "invalid_candidates_excluded": self.tracks["ap_candidates"].counts["invalid_geometry_predictions"],
                **{k: v for k, v in stats.items() if not isinstance(v, _Conditional)},
                "historical_matched_pair_hit": _safe_div(stats["historical_pair_hits"], stats["assigned"]),
                "joint_success_full_gt_recall": _safe_div(stats["joint_successes"], n_pairs),
                "conditional_assigned": stats["conditional_assigned"].result(n_inside),
                "conditional_head_iou_valid": stats["conditional_head_iou_valid"].result(n_inside)}
        if self.per_image is not None:
            result["per_image"] = self.per_image
        return result


def evaluate_records(records: Iterable[Mapping], config=Protocol(), keep_per_image=False):
    evaluator = Evaluator(config, keep_per_image=keep_per_image)
    for record in records:
        evaluator.update(record)
    return evaluator.result()
