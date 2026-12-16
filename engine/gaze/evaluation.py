import csv
import json
import math
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch
from tabulate import tabulate

from ..core import register
from ..data.dataset import CocoEvaluator, get_coco_api_from_dataset
from ..edgecrafter import box_ops as ecdet_box_ops
from ..edgecrafter.postprocessor import PostProcessor
from ..misc import dist_utils
from .greedy_matcher import GreedyCOCOMatcher
from .hgttr.criteria.evals.GazeHeatmapAUC import GazeHeatmapAUC
from .hgttr.criteria.evals.GazeHeatmapNativeAUC import GazeHeatmapNativeAUC
from .hgttr.criteria.evals.GazeMAP import GazeMAP
from .hgttr.criteria.evals.GazePairAccuracy import GazePairAccuracy
from .hgttr.criteria.evals.GazePointAvgDistance import GazePointAvgDistance
from .hgttr.criteria.evals.GazePointMinDistance import GazePointMinDistance
from .hgttr.criteria.evals.GazeWatchOutsideAP import GazeWatchOutsideAP
from .hgttr.criteria.evals._records import synchronize_image_records
from .hgttr.utils import box_ops


@register()
class GazeCocoEvaluation:
    __inject__ = ["matcher"]
    _TARGET_ALIGNED_KEYS = (
        "boxes",
        "labels",
        "img_size",
        "gaze_points",
        "gaze_points_padding",
        "gaze_watch_outside",
        "is_aux",
        "has_gaze_gt",
        "has_outside_gt",
        "gaze_heatmaps",
    )

    @staticmethod
    def _build_matched_gaze_metrics(gaze_heatmap_size, include_watch_outside_ap):
        metrics = OrderedDict(
            [
                (
                    "gaze_point_avg_distance",
                    GazePointAvgDistance(gaze_heatmap_size=gaze_heatmap_size),
                ),
                (
                    "gaze_point_min_distance",
                    GazePointMinDistance(gaze_heatmap_size=gaze_heatmap_size),
                ),
                (
                    "gaze_heatmap_auc",
                    GazeHeatmapAUC(gaze_heatmap_size=gaze_heatmap_size),
                ),
            ]
        )
        if include_watch_outside_ap:
            metrics["gaze_watch_outside_ap"] = GazeWatchOutsideAP()
        return metrics

    @staticmethod
    def _build_gazehta_metrics(
        gaze_heatmap_size,
        include_min_distance,
        include_watch_outside_ap,
        native_auc_protocol=None,
    ):
        metrics = OrderedDict(
            [
                (
                    "gazehta_auc",
                    GazeHeatmapAUC(
                        gaze_heatmap_size=gaze_heatmap_size,
                        metric_name="gazehta_auc",
                    ),
                ),
                (
                    "gazehta_avg_distance",
                    GazePointAvgDistance(
                        gaze_heatmap_size=gaze_heatmap_size,
                        metric_name="gazehta_avg_distance",
                    ),
                ),
                (
                    "gazehta_map",
                    GazePairAccuracy(
                        gaze_heatmap_size=gaze_heatmap_size,
                        metric_name="gazehta_map",
                    ),
                ),
            ]
        )
        if include_min_distance:
            metrics["gazehta_min_distance"] = GazePointMinDistance(
                gaze_heatmap_size=gaze_heatmap_size,
                metric_name="gazehta_min_distance",
            )
        if include_watch_outside_ap:
            metrics["gazehta_watch_outside_ap"] = GazeWatchOutsideAP(
                metric_name="gazehta_watch_outside_ap"
            )
        if native_auc_protocol:
            # Benchmark-native AUC (ChildPlay/VAT Gaussian tolerance region or
            # GOO 5x5 grid) reported next to the pixel-level gazehta_auc.
            metrics["gazehta_native_auc"] = GazeHeatmapNativeAUC(
                gaze_heatmap_size=gaze_heatmap_size,
                protocol=native_auc_protocol,
                metric_name="gazehta_native_auc",
            )
        return metrics

    @staticmethod
    def _gaze_point_sweep_weight_token(weight):
        value = f"{float(weight):.12g}"
        return value.replace("-", "m").replace("+", "").replace(".", "p")

    @classmethod
    def _build_gazehta_sweep_metrics(
        cls,
        weight,
        gaze_heatmap_size,
        include_min_distance,
        include_watch_outside_ap,
    ):
        prefix = f"gazehta_sweep_w{cls._gaze_point_sweep_weight_token(weight)}"
        metrics = OrderedDict(
            [
                (
                    "auc",
                    GazeHeatmapAUC(
                        gaze_heatmap_size=gaze_heatmap_size,
                        metric_name=f"{prefix}_auc",
                    ),
                ),
                (
                    "avg_distance",
                    GazePointAvgDistance(
                        gaze_heatmap_size=gaze_heatmap_size,
                        metric_name=f"{prefix}_avg_distance",
                    ),
                ),
                (
                    "map",
                    GazePairAccuracy(
                        gaze_heatmap_size=gaze_heatmap_size,
                        metric_name=f"{prefix}_map",
                    ),
                ),
            ]
        )
        if include_min_distance:
            metrics["min_distance"] = GazePointMinDistance(
                gaze_heatmap_size=gaze_heatmap_size,
                metric_name=f"{prefix}_min_distance",
            )
        if include_watch_outside_ap:
            metrics["watch_outside_ap"] = GazeWatchOutsideAP(
                metric_name=f"{prefix}_watch_outside_ap"
            )
        return metrics

    @staticmethod
    def _validate_sweep_weights(weights):
        if weights is None:
            return tuple()
        if isinstance(weights, (str, bytes)):
            raise TypeError("gazehta_gaze_point_sweep_weights must be a sequence")

        normalized = []
        for value in weights:
            weight = float(value)
            if not math.isfinite(weight) or weight < 0:
                raise ValueError(
                    "gazehta_gaze_point_sweep_weights must contain finite, "
                    "non-negative values"
                )
            normalized.append(weight)
        if len(set(normalized)) != len(normalized):
            raise ValueError("gazehta_gaze_point_sweep_weights must be unique")
        if normalized and 0.0 not in normalized:
            raise ValueError(
                "gazehta_gaze_point_sweep_weights must include 0 for the baseline"
            )
        return tuple(normalized)

    def __init__(
        self,
        matcher,
        val_dataset=None,
        gaze_heatmap_size: int = 64,
        gaze_map_iou_threshold: float = 0.5,
        gaze_map_l2_threshold: float = 0.15,
        gaze_map_face_score_threshold: float = 0.5,
        gaze_map_use_face_class_head: bool = False,
        report_gaze_map_pair: bool = False,
        gaze_map_det_metric_name: str = "gaze_map",
        gaze_map_pair_metric_name: str = "gaze_map_pair",
        report_gaze_map_ignore_aux: bool = False,
        gaze_map_ignore_aux_iou_threshold: float = 0.5,
        gaze_map_ignore_aux_iou_thresholds: list[float] | tuple[float, ...] | None = None,
        report_bbox_ap_ignore_aux: bool = False,
        bbox_ignore_aux_iou_threshold: float = 0.5,
        include_watch_outside_ap: bool = True,
        bbox_num_top_queries: int = 20,
        bbox_num_classes: int = 1,
        bbox_use_focal_loss: bool = True,
        bbox_iou_types=("bbox",),
        bbox_verbose: bool = False,
        bbox_summary_mode: str = "compact",
        bbox_output_source: str = "decoder",
        use_hungarian_gaze_eval: bool = True,
        use_coco_greedy_eval: bool = False,
        report_gazehta_metrics: bool = True,
        gazehta_include_min_distance: bool | None = None,
        gazehta_native_auc: str | None = None,
        gazehta_gaze_point_sweep_weights=None,
        gazehta_gaze_point_sweep_output_dir: str | None = None,
        coco_greedy_num_top_queries: int = 100,
        coco_greedy_iou_threshold: float = 0.5,
        coco_greedy_score_source: str = "det",
        coco_l2_distance_metric_name: str | None = None,
        suppress_coco_point_distance_metrics: bool = False,
    ):
        super().__init__()

        self.matcher = matcher
        self.gaze_heatmap_size = gaze_heatmap_size
        sweep_weights = self._validate_sweep_weights(
            gazehta_gaze_point_sweep_weights
        )
        self.use_hungarian_gaze_eval = use_hungarian_gaze_eval
        self.report_gazehta_metrics = report_gazehta_metrics
        if (
            not use_hungarian_gaze_eval
            and not use_coco_greedy_eval
            and not report_gazehta_metrics
            and not sweep_weights
        ):
            raise ValueError(
                "At least one gaze evaluation mode must be enabled: "
                "use_hungarian_gaze_eval, use_coco_greedy_eval, or "
                "report_gazehta_metrics/gazehta_gaze_point_sweep_weights"
            )
        self.gaze_map_eval = GazeMAP(
            gaze_heatmap_size=gaze_heatmap_size,
            iou_threshold=gaze_map_iou_threshold,
            l2_threshold=gaze_map_l2_threshold,
            face_score_threshold=gaze_map_face_score_threshold,
            use_face_class_head=gaze_map_use_face_class_head,
            metric_name=gaze_map_det_metric_name,
        )
        self.gaze_map_det_metric_name = gaze_map_det_metric_name
        self.gaze_map_pair_metric_name = gaze_map_pair_metric_name
        self.gaze_map_pair_eval = None
        if report_gaze_map_pair:
            self.gaze_map_pair_eval = GazeMAP(
                gaze_heatmap_size=gaze_heatmap_size,
                iou_threshold=gaze_map_iou_threshold,
                l2_threshold=gaze_map_l2_threshold,
                face_score_threshold=gaze_map_face_score_threshold,
                score_source="pair",
                metric_name=gaze_map_pair_metric_name,
            )
        self.gaze_evals = (
            self._build_matched_gaze_metrics(
                gaze_heatmap_size,
                include_watch_outside_ap,
            )
            if use_hungarian_gaze_eval
            else OrderedDict()
        )
        if gazehta_include_min_distance is None:
            gazehta_include_min_distance = not include_watch_outside_ap
        self.gazehta_evals = (
            self._build_gazehta_metrics(
                gaze_heatmap_size,
                gazehta_include_min_distance,
                include_watch_outside_ap,
                native_auc_protocol=gazehta_native_auc,
            )
            if report_gazehta_metrics
            else OrderedDict()
        )
        self.gazehta_gaze_point_sweep_weights = sweep_weights
        self.gazehta_gaze_point_sweep_output_dir = (
            Path(gazehta_gaze_point_sweep_output_dir)
            if gazehta_gaze_point_sweep_output_dir
            else None
        )
        self.gazehta_gaze_point_sweep_evals = OrderedDict(
            (
                weight,
                self._build_gazehta_sweep_metrics(
                    weight,
                    gaze_heatmap_size,
                    gazehta_include_min_distance,
                    include_watch_outside_ap,
                ),
            )
            for weight in self.gazehta_gaze_point_sweep_weights
        )
        self.gazehta_gaze_point_sweep_records = OrderedDict(
            (weight, {}) for weight in self.gazehta_gaze_point_sweep_weights
        )

        self.gaze_map_ignore_aux_evals = OrderedDict()
        if report_gaze_map_ignore_aux:
            if gaze_map_ignore_aux_iou_thresholds is None:
                ignore_thresholds = [
                    ("gaze_map_ignore_aux", gaze_map_ignore_aux_iou_threshold)
                ]
            else:
                if not isinstance(gaze_map_ignore_aux_iou_thresholds, (list, tuple)):
                    raise TypeError(
                        "gaze_map_ignore_aux_iou_thresholds must be a list or tuple"
                    )
                if not gaze_map_ignore_aux_iou_thresholds:
                    raise ValueError(
                        "gaze_map_ignore_aux_iou_thresholds must not be empty"
                    )
                threshold_values = [
                    float(value) for value in gaze_map_ignore_aux_iou_thresholds
                ]
                if len(set(threshold_values)) != len(threshold_values):
                    raise ValueError(
                        "gaze_map_ignore_aux_iou_thresholds must be unique"
                    )
                ignore_thresholds = [
                    (self._gaze_ignore_metric_name(value), value)
                    for value in threshold_values
                ]

            for metric_name, ignore_threshold in ignore_thresholds:
                self.gaze_map_ignore_aux_evals[metric_name] = GazeMAP(
                    gaze_heatmap_size=gaze_heatmap_size,
                    iou_threshold=gaze_map_iou_threshold,
                    l2_threshold=gaze_map_l2_threshold,
                    face_score_threshold=gaze_map_face_score_threshold,
                    use_face_class_head=gaze_map_use_face_class_head,
                    metric_name=metric_name,
                    ignore_box_key="gaze_ignore_boxes",
                    ignore_iou_threshold=ignore_threshold,
                )

        self.use_coco_greedy_eval = use_coco_greedy_eval
        self.coco_l2_distance_metric_name = coco_l2_distance_metric_name
        self.suppress_coco_point_distance_metrics = suppress_coco_point_distance_metrics
        self.gaze_evals_coco = OrderedDict()
        if use_coco_greedy_eval:
            self.coco_greedy_matcher = GreedyCOCOMatcher(
                num_top_queries=coco_greedy_num_top_queries,
                iou_threshold=coco_greedy_iou_threshold,
                num_classes=bbox_num_classes,
                use_focal_loss=bbox_use_focal_loss,
                score_source=coco_greedy_score_source,
            )
            self.gaze_evals_coco = self._build_matched_gaze_metrics(
                gaze_heatmap_size,
                include_watch_outside_ap,
            )

        self.bbox_postprocessor = PostProcessor(
            num_classes=bbox_num_classes,
            use_focal_loss=bbox_use_focal_loss,
            num_top_queries=bbox_num_top_queries,
            remap_mscoco_category=False,
        )
        if bbox_output_source not in ("decoder", "encoder_proposals"):
            raise ValueError(
                "bbox_output_source must be 'decoder' or 'encoder_proposals'"
            )
        self.bbox_output_source = bbox_output_source
        if bbox_summary_mode not in ("compact", "full"):
            raise ValueError("bbox_summary_mode must be 'compact' or 'full'")
        self.bbox_summary_mode = bbox_summary_mode
        if not 0.0 <= bbox_ignore_aux_iou_threshold <= 1.0:
            raise ValueError("bbox_ignore_aux_iou_threshold must be in [0, 1]")
        self.bbox_ignore_aux_iou_threshold = bbox_ignore_aux_iou_threshold
        self.coco_evaluator = None
        self.coco_evaluator_ignore_aux = None
        self.bbox_category_names = None
        if val_dataset is not None:
            coco_gt = get_coco_api_from_dataset(val_dataset)
            categories = sorted(coco_gt.dataset.get("categories", []), key=lambda cat: cat["id"])
            self.bbox_category_names = [
                cat.get("name", "face" if cat.get("id") == 0 else str(cat.get("id")))
                for cat in categories
            ]
            self.coco_evaluator = CocoEvaluator(
                coco_gt=coco_gt,
                iou_types=list(bbox_iou_types),
                verbose=bbox_verbose,
            )
            if report_bbox_ap_ignore_aux:
                self.coco_evaluator_ignore_aux = CocoEvaluator(
                    coco_gt=coco_gt,
                    iou_types=["bbox"],
                    verbose=bbox_verbose,
                )
        elif report_bbox_ap_ignore_aux:
            raise ValueError(
                "report_bbox_ap_ignore_aux=True requires a validation dataset"
            )

    @staticmethod
    def _get_src_permutation_idx(indices):
        batch_idx = torch.cat(
            [torch.full_like(src, i) for i, (src, _) in enumerate(indices)]
        )
        src_idx = torch.cat([src for (src, _) in indices])
        return batch_idx, src_idx

    @staticmethod
    def _gaze_ignore_metric_name(iou_threshold):
        percentage = f"{iou_threshold * 100:.10f}".rstrip("0").rstrip(".")
        return f"gaze_map_ignore_aux_iou{percentage.replace('.', 'p')}"

    def _filter_face_detections(self, results):
        filtered = []
        for output in results:
            face_mask = output["labels"] == 0
            filtered.append(
                {
                    "scores": output["scores"][face_mask],
                    "labels": output["labels"][face_mask],
                    "boxes": output["boxes"][face_mask],
                }
            )
        return filtered

    def _filter_bbox_detections_for_aux_ignore(self, results, targets):
        if len(results) != len(targets):
            raise ValueError(
                "results and targets must contain the same number of images"
            )

        filtered_results = []
        for output, target in zip(results, targets):
            if "gaze_ignore_boxes" not in target:
                raise KeyError(
                    "bbox aux-ignore evaluation requires "
                    "target['gaze_ignore_boxes']"
                )

            prediction_boxes = output["boxes"]
            target_boxes = target["boxes"].to(
                device=prediction_boxes.device,
                dtype=prediction_boxes.dtype,
            )
            ignore_boxes = target["gaze_ignore_boxes"].to(
                device=prediction_boxes.device,
                dtype=prediction_boxes.dtype,
            )
            orig_size = target["orig_size"].to(
                device=prediction_boxes.device,
                dtype=prediction_boxes.dtype,
            )
            image_height, image_width = orig_size.unbind(0)
            scale = torch.stack(
                (image_width, image_height, image_width, image_height)
            )
            target_boxes = box_ops.box_cxcywh_to_xyxy(target_boxes) * scale
            ignore_boxes = box_ops.box_cxcywh_to_xyxy(ignore_boxes) * scale

            official_match = torch.zeros(
                len(prediction_boxes),
                dtype=torch.bool,
                device=prediction_boxes.device,
            )
            if len(prediction_boxes) and len(target_boxes):
                official_ious, _ = box_ops.box_iou(prediction_boxes, target_boxes)
                # COCO AP starts at IoU 0.5. Preserve every prediction that may
                # match an official GT and let COCOeval handle duplicates.
                official_match = official_ious.amax(dim=1) >= 0.5

            ignore_match = torch.zeros_like(official_match)
            if len(prediction_boxes) and len(ignore_boxes):
                ignore_ious, _ = box_ops.box_iou(prediction_boxes, ignore_boxes)
                ignore_match = (
                    ignore_ious.amax(dim=1)
                    >= self.bbox_ignore_aux_iou_threshold
                )

            keep = official_match | ~ignore_match
            filtered_results.append(
                {key: value[keep] for key, value in output.items()}
            )

        return filtered_results

    @classmethod
    def _select_supervised_targets(cls, targets, mask_keys):
        selected_targets = []
        for target in targets:
            num_targets = len(target["boxes"])
            mask = torch.zeros(num_targets, dtype=torch.bool)
            for mask_key in mask_keys:
                if mask_key not in target or target[mask_key].ndim != 1:
                    raise ValueError(
                        f"each target must contain a one-dimensional {mask_key!r} mask"
                    )
                if len(target[mask_key]) != num_targets:
                    raise ValueError(
                        f"target[{mask_key!r}] must align with target['boxes']"
                    )
                mask = mask | target[mask_key].bool().cpu()
            mask = mask.to(target["boxes"].device)

            selected = dict(target)
            for key in cls._TARGET_ALIGNED_KEYS:
                if key not in selected:
                    continue
                if len(selected[key]) != num_targets:
                    raise ValueError(
                        f"target[{key!r}] must align with target['boxes']"
                    )
                selected[key] = selected[key][mask]
            selected_targets.append(selected)
        return selected_targets

    _METRIC_MASK_KEYS = {
        "gaze_watch_outside_ap": ("has_outside_gt",),
    }

    def _update_matched_gaze_metrics(self, metrics, matcher, outputs, targets):
        metric_groups = OrderedDict()
        for name, fn in metrics.items():
            mask_keys = self._METRIC_MASK_KEYS.get(name, ("has_gaze_gt",))
            metric_groups.setdefault(mask_keys, OrderedDict())[name] = fn

        for mask_keys, metric_group in metric_groups.items():
            selected_targets = self._select_supervised_targets(targets, mask_keys)
            matcher_outputs = matcher(outputs, selected_targets)
            indices = (
                matcher_outputs["indices"]
                if isinstance(matcher_outputs, dict)
                else matcher_outputs
            )
            src_permutation_idx = self._get_src_permutation_idx(indices)
            for fn in metric_group.values():
                fn(
                    outputs,
                    selected_targets,
                    indices,
                    src_permutation_idx=src_permutation_idx,
                )

    @staticmethod
    def _filter_matched_indices(indices, targets, mask_key):
        filtered = []
        for target, (src_indices, target_indices) in zip(targets, indices):
            if mask_key not in target or target[mask_key].ndim != 1:
                raise ValueError(
                    f"each target must contain a one-dimensional {mask_key!r} mask"
                )
            target_mask = target[mask_key]
            keep = target_mask[
                target_indices.to(device=target_mask.device)
            ].bool()
            filtered.append(
                (
                    src_indices[keep.to(device=src_indices.device)],
                    target_indices[keep.to(device=target_indices.device)],
                )
            )
        return filtered

    def _update_gazehta_metrics(self, outputs, targets):
        # GazeHTA sends one shared Hungarian assignment to all five metrics.
        # Here the assignment is produced by EdgeGaze's configured matcher and
        # excludes auxiliary faces that have no official gaze annotation.
        selected_targets = self._select_supervised_targets(
            targets,
            ("has_gaze_gt", "has_outside_gt"),
        )
        matcher_outputs = self.matcher(outputs, selected_targets)
        all_indices = (
            matcher_outputs["indices"]
            if isinstance(matcher_outputs, dict)
            else matcher_outputs
        )
        inside_indices = self._filter_matched_indices(
            all_indices,
            selected_targets,
            "has_gaze_gt",
        )
        outside_label_indices = self._filter_matched_indices(
            all_indices,
            selected_targets,
            "has_outside_gt",
        )

        for name, fn in self.gazehta_evals.items():
            if name in (
                "gazehta_auc",
                "gazehta_native_auc",
                "gazehta_avg_distance",
                "gazehta_min_distance",
            ):
                metric_indices = inside_indices
            elif name == "gazehta_watch_outside_ap":
                metric_indices = outside_label_indices
            else:
                metric_indices = all_indices
            fn(
                outputs,
                selected_targets,
                metric_indices,
                src_permutation_idx=self._get_src_permutation_idx(metric_indices),
            )

    def _update_gazehta_sweep_metric_set(
        self,
        metrics,
        outputs,
        selected_targets,
        all_indices,
    ):
        inside_indices = self._filter_matched_indices(
            all_indices,
            selected_targets,
            "has_gaze_gt",
        )
        outside_label_indices = self._filter_matched_indices(
            all_indices,
            selected_targets,
            "has_outside_gt",
        )
        for name, fn in metrics.items():
            if name in ("auc", "avg_distance", "min_distance"):
                metric_indices = inside_indices
            elif name == "watch_outside_ap":
                metric_indices = outside_label_indices
            else:
                metric_indices = all_indices
            fn(
                outputs,
                selected_targets,
                metric_indices,
                src_permutation_idx=self._get_src_permutation_idx(metric_indices),
            )

    def _selected_detection_cost(
        self,
        outputs,
        target,
        batch_idx,
        src_idx,
        target_idx,
    ):
        matcher = self.matcher
        if not all(
            hasattr(matcher, name)
            for name in ("cost_class", "cost_bbox", "cost_giou")
        ):
            return None

        pred_box = outputs["pred_boxes"][batch_idx, src_idx]
        target_box = target["boxes"][target_idx].to(
            device=pred_box.device,
            dtype=pred_box.dtype,
        )
        bbox_cost = torch.abs(pred_box - target_box).sum()
        # Use the exact box conversion and GIoU implementation used by the
        # configured EdgeCrafter matcher.  Its cxcywh conversion clamps
        # negative predicted widths/heights to zero; the HGTTR helper used by
        # the metric classes does not, and would assert for low-quality queries
        # that can be selected by very large gaze-point weights.
        giou_cost = -ecdet_box_ops.generalized_box_iou(
            ecdet_box_ops.box_cxcywh_to_xyxy(pred_box[None]),
            ecdet_box_ops.box_cxcywh_to_xyxy(target_box[None]),
        )[0, 0]

        class_cost_type = getattr(matcher, "class_cost_type", "ecdet")
        if class_cost_type == "face_softmax":
            if "pred_face_logits" not in outputs:
                return None
            class_cost = -outputs["pred_face_logits"][batch_idx, src_idx].softmax(
                dim=-1
            )[0]
        else:
            label = int(target["labels"][target_idx].item())
            logits = outputs["pred_logits"][batch_idx, src_idx]
            if getattr(matcher, "use_focal_loss", False):
                probability = logits.sigmoid()[label]
                alpha = float(getattr(matcher, "alpha", 0.25))
                gamma = float(getattr(matcher, "gamma", 2.0))
                negative = (
                    (1 - alpha)
                    * probability.pow(gamma)
                    * (-(1 - probability + 1e-8).log())
                )
                positive = (
                    alpha
                    * (1 - probability).pow(gamma)
                    * (-(probability + 1e-8).log())
                )
                class_cost = positive - negative
            else:
                class_cost = -logits.softmax(dim=-1)[label]

        total = (
            float(matcher.cost_class) * class_cost
            + float(matcher.cost_bbox) * bbox_cost
            + float(matcher.cost_giou) * giou_cost
        )
        return float(total.item())

    def _record_gazehta_sweep_diagnostics(
        self,
        outputs,
        selected_targets,
        indices_by_weight,
    ):
        baseline_indices = indices_by_weight[0.0]
        for weight, indices in indices_by_weight.items():
            weight_records = self.gazehta_gaze_point_sweep_records[weight]
            for batch_idx, (target, current, baseline) in enumerate(
                zip(selected_targets, indices, baseline_indices)
            ):
                src_indices, target_indices = current
                baseline_src, baseline_target = baseline
                baseline_by_target = {
                    int(target_idx): int(src_idx)
                    for src_idx, target_idx in zip(baseline_src, baseline_target)
                }
                record = {
                    "query_changed": [],
                    "head_iou": [],
                    "negative_box_size": [],
                    "gaze_distance": [],
                    "detection_cost": [],
                }
                for src_idx_tensor, target_idx_tensor in zip(
                    src_indices,
                    target_indices,
                ):
                    src_idx = int(src_idx_tensor.item())
                    target_idx = int(target_idx_tensor.item())
                    if target_idx in baseline_by_target:
                        record["query_changed"].append(
                            float(src_idx != baseline_by_target[target_idx])
                        )

                    pred_box = ecdet_box_ops.box_cxcywh_to_xyxy(
                        outputs["pred_boxes"][batch_idx, src_idx][None]
                    )
                    raw_pred_box = outputs["pred_boxes"][batch_idx, src_idx]
                    record["negative_box_size"].append(
                        float(bool((raw_pred_box[2:] < 0).any().item()))
                    )
                    target_box = ecdet_box_ops.box_cxcywh_to_xyxy(
                        target["boxes"][target_idx][None].to(
                            device=pred_box.device,
                            dtype=pred_box.dtype,
                        )
                    )
                    iou, _ = ecdet_box_ops.box_iou(pred_box, target_box)
                    record["head_iou"].append(float(iou.item()))

                    if bool(target["has_gaze_gt"][target_idx].item()):
                        padding = target["gaze_points_padding"][target_idx].bool()
                        points = target["gaze_points"][target_idx][~padding]
                        if len(points):
                            heatmap = outputs["pred_gaze_heatmap"][
                                batch_idx, src_idx
                            ].reshape(
                                self.gaze_heatmap_size,
                                self.gaze_heatmap_size,
                            )
                            peak_idx = int(heatmap.argmax().item())
                            pred_point = heatmap.new_tensor(
                                [
                                    peak_idx % self.gaze_heatmap_size,
                                    peak_idx // self.gaze_heatmap_size,
                                ]
                            ) / self.gaze_heatmap_size
                            target_point = points.to(
                                device=heatmap.device,
                                dtype=heatmap.dtype,
                            ).mean(dim=0)
                            record["gaze_distance"].append(
                                float(torch.linalg.vector_norm(pred_point - target_point).item())
                            )

                    detection_cost = self._selected_detection_cost(
                        outputs,
                        target,
                        batch_idx,
                        src_idx,
                        target_idx,
                    )
                    if detection_cost is not None:
                        record["detection_cost"].append(detection_cost)

                image_id = int(target["image_id"].item())
                weight_records[image_id] = record

    def _update_gazehta_gaze_point_sweep(self, outputs, targets):
        selected_targets = self._select_supervised_targets(
            targets,
            ("has_gaze_gt", "has_outside_gt"),
        )
        indices_by_weight = OrderedDict()
        for weight, metrics in self.gazehta_gaze_point_sweep_evals.items():
            matcher_outputs = self.matcher(
                outputs,
                selected_targets,
                cost_gaze_point_override=weight,
            )
            indices = (
                matcher_outputs["indices"]
                if isinstance(matcher_outputs, dict)
                else matcher_outputs
            )
            indices_by_weight[weight] = indices
            self._update_gazehta_sweep_metric_set(
                metrics,
                outputs,
                selected_targets,
                indices,
            )
        self._record_gazehta_sweep_diagnostics(
            outputs,
            selected_targets,
            indices_by_weight,
        )

    def _iter_gaze_metrics(self):
        yield self.gaze_map_eval
        if self.gaze_map_pair_eval is not None:
            yield self.gaze_map_pair_eval
        for metrics in (
            self.gaze_evals,
            self.gaze_evals_coco,
            self.gazehta_evals,
            self.gaze_map_ignore_aux_evals,
        ):
            yield from metrics.values()
        for metrics in self.gazehta_gaze_point_sweep_evals.values():
            yield from metrics.values()

    def _iter_coco_evaluators(self):
        for evaluator in (self.coco_evaluator, self.coco_evaluator_ignore_aux):
            if evaluator is not None:
                yield evaluator

    def set_epoch(self, epoch):
        if hasattr(self.matcher, "set_epoch"):
            self.matcher.set_epoch(epoch)

    def __call__(self, outputs, targets):
        outputs_without_aux = {
            k: v
            for k, v in outputs.items()
            if k not in ("aux_outputs", "enc_aux_outputs", "pre_outputs")
        }
        self.gaze_map_eval(outputs_without_aux, targets)
        if self.gaze_map_pair_eval is not None:
            self.gaze_map_pair_eval(outputs_without_aux, targets)
        if self.use_hungarian_gaze_eval:
            self._update_matched_gaze_metrics(
                self.gaze_evals,
                self.matcher,
                outputs_without_aux,
                targets,
            )

        if self.use_coco_greedy_eval:
            self._update_matched_gaze_metrics(
                self.gaze_evals_coco,
                self.coco_greedy_matcher,
                outputs_without_aux,
                targets,
            )
        if self.report_gazehta_metrics:
            self._update_gazehta_metrics(outputs_without_aux, targets)
        if self.gazehta_gaze_point_sweep_evals:
            self._update_gazehta_gaze_point_sweep(
                outputs_without_aux,
                targets,
            )

        for metric in self.gaze_map_ignore_aux_evals.values():
            metric(outputs_without_aux, targets)

        if self.coco_evaluator is not None:
            orig_target_sizes = torch.stack([t["orig_size"] for t in targets], dim=0)
            bbox_outputs = outputs_without_aux
            if self.bbox_output_source == "encoder_proposals":
                bbox_outputs = outputs.get("encoder_proposal_outputs")
                if bbox_outputs is None:
                    raise RuntimeError(
                        "bbox_output_source='encoder_proposals' requires "
                        "EdgeGazeTransformer.return_encoder_proposal_outputs=True"
                    )
            results = self.bbox_postprocessor(bbox_outputs, orig_target_sizes)
            results = self._filter_face_detections(results)
            res = {
                target["image_id"].item(): output
                for target, output in zip(targets, results)
            }
            self.coco_evaluator.update(res)
            if self.coco_evaluator_ignore_aux is not None:
                ignore_aux_results = self._filter_bbox_detections_for_aux_ignore(
                    results,
                    targets,
                )
                ignore_aux_res = {
                    target["image_id"].item(): output
                    for target, output in zip(targets, ignore_aux_results)
                }
                self.coco_evaluator_ignore_aux.update(ignore_aux_res)

    def reset(self):
        for metric in self._iter_gaze_metrics():
            metric.reset_metrics()
        self.gazehta_gaze_point_sweep_records = OrderedDict(
            (weight, {}) for weight in self.gazehta_gaze_point_sweep_weights
        )
        for evaluator in self._iter_coco_evaluators():
            evaluator.cleanup()

    def synchronize_between_processes(self):
        for metric in self._iter_gaze_metrics():
            metric.synchronize_between_processes()
        for weight, records in self.gazehta_gaze_point_sweep_records.items():
            self.gazehta_gaze_point_sweep_records[weight] = (
                synchronize_image_records(records)
            )
        for evaluator in self._iter_coco_evaluators():
            evaluator.synchronize_between_processes()

    def accumulate(self):
        for evaluator in self._iter_coco_evaluators():
            evaluator.accumulate()

    @staticmethod
    def _get_coco_bbox_stats(coco_evaluator):
        if coco_evaluator is None or "bbox" not in coco_evaluator.coco_eval:
            return None
        return np.asarray(coco_evaluator.coco_eval["bbox"].stats).tolist()

    def _materialize_coco_stats(self):
        for evaluator in self._iter_coco_evaluators():
            evaluator.summarize(silent=True)
            bbox_stats = self._get_coco_bbox_stats(evaluator)
            if bbox_stats is not None and len(bbox_stats) != 12:
                raise RuntimeError(
                    "COCO bbox summarize() must produce 12 statistics, "
                    f"but produced {len(bbox_stats)}"
                )

    def _summarize_bbox_by_class(
        self,
        coco_evaluator,
        title="### Class-wise Evaluation Metrics ###",
    ):
        if "bbox" not in coco_evaluator.coco_eval:
            return

        coco_eval = coco_evaluator.coco_eval["bbox"]
        precisions = coco_eval.eval.get("precision") if coco_eval.eval else None
        if precisions is None or precisions.size == 0:
            return
        if precisions.shape[2] <= 1:
            return

        def _valid_mean(values):
            valid = values[values > -1]
            return float(valid.mean() * 100) if valid.size else float("nan")

        ap = np.array(
            [_valid_mean(precisions[:, :, k, 0, -1]) for k in range(precisions.shape[2])]
        )
        ap_50 = np.array(
            [_valid_mean(precisions[0, :, k, 0, -1]) for k in range(precisions.shape[2])]
        )
        labels = self.bbox_category_names or [str(i) for i in range(len(ap))]
        rows = [
            [labels[i], f"{ap[i]:.2f}", f"{ap_50[i]:.2f}"]
            for i in range(min(len(labels), len(ap)))
        ]
        if not rows:
            return

        print()
        print(title)
        print(
            tabulate(
                rows,
                headers=["class", "bbox-AP", "bbox-AP50"],
                tablefmt="pretty",
            )
        )

    def _summarize_bbox(self, coco_evaluator, title, class_title=None):
        print(f"{title}:")
        if self.bbox_summary_mode == "full":
            coco_evaluator.summarize()
            self._summarize_bbox_by_class(
                coco_evaluator,
                title=class_title or "### Class-wise Evaluation Metrics ###",
            )
            return

        stats = self._get_coco_bbox_stats(coco_evaluator)
        print(f"  bbox_ap: {stats[0]:.6f}")
        print(f"  bbox_ap50: {stats[1]:.6f}")
        print(f"  bbox_ar100: {stats[8]:.6f}")

    @staticmethod
    def _mean_sweep_record_field(records, field):
        values = [
            value
            for image_record in records.values()
            for value in image_record[field]
        ]
        return sum(values) / len(values) if values else math.nan

    def _gazehta_sweep_diagnostic_metrics(self, weight):
        records = self.gazehta_gaze_point_sweep_records[weight]
        head_ious = [
            value
            for image_record in records.values()
            for value in image_record["head_iou"]
        ]
        return {
            "query_change_rate": self._mean_sweep_record_field(
                records,
                "query_changed",
            ),
            "mean_head_iou": (
                sum(head_ious) / len(head_ious) if head_ious else math.nan
            ),
            "head_iou_gt_0_5": (
                sum(value > 0.5 for value in head_ious) / len(head_ious)
                if head_ious
                else math.nan
            ),
            "negative_box_size_rate": self._mean_sweep_record_field(
                records,
                "negative_box_size",
            ),
            "selected_gaze_distance": self._mean_sweep_record_field(
                records,
                "gaze_distance",
            ),
            "selected_detection_cost": self._mean_sweep_record_field(
                records,
                "detection_cost",
            ),
            "num_unique_images": len(records),
            "num_people": len(head_ious),
        }

    def _gazehta_sweep_rows(self, metrics):
        rows = []
        for weight in self.gazehta_gaze_point_sweep_weights:
            prefix = (
                "gazehta_sweep_w"
                f"{self._gaze_point_sweep_weight_token(weight)}"
            )
            row = {
                "weight": weight,
                "auc": metrics.get(f"{prefix}_auc", math.nan),
                "avg_distance": metrics.get(
                    f"{prefix}_avg_distance",
                    math.nan,
                ),
                "min_distance": metrics.get(
                    f"{prefix}_min_distance",
                    math.nan,
                ),
                "map": metrics.get(f"{prefix}_map", math.nan),
                "watch_outside_ap": metrics.get(
                    f"{prefix}_watch_outside_ap",
                    math.nan,
                ),
            }
            for name in (
                "query_change_rate",
                "mean_head_iou",
                "head_iou_gt_0_5",
                "negative_box_size_rate",
                "selected_gaze_distance",
                "selected_detection_cost",
                "num_unique_images",
                "num_people",
            ):
                row[name] = metrics[f"{prefix}_{name}"]
            rows.append(row)
        return rows

    def export_gaze_point_sweep_results(self, output_dir=None, metrics=None):
        if not self.gazehta_gaze_point_sweep_evals:
            return []
        metrics = self.get_metrics() if metrics is None else metrics
        rows = self._gazehta_sweep_rows(metrics)
        destination = (
            Path(output_dir)
            if output_dir is not None
            else self.gazehta_gaze_point_sweep_output_dir
        )
        if destination is None or not dist_utils.is_main_process():
            return rows

        destination.mkdir(parents=True, exist_ok=True)
        csv_path = destination / "gaze_point_weight_sweep.csv"
        json_path = destination / "gaze_point_weight_sweep.json"
        fieldnames = list(rows[0])
        with csv_path.open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=fieldnames)
            writer.writeheader()
            for row in rows:
                writer.writerow(
                    {
                        key: (
                            ""
                            if isinstance(value, float) and not math.isfinite(value)
                            else value
                        )
                        for key, value in row.items()
                    }
                )

        json_rows = [
            {
                key: (
                    None
                    if isinstance(value, float) and not math.isfinite(value)
                    else value
                )
                for key, value in row.items()
            }
            for row in rows
        ]
        with json_path.open("w", encoding="utf-8") as file:
            json.dump(
                {"results": json_rows},
                file,
                indent=2,
                allow_nan=False,
            )
            file.write("\n")
        return rows

    def summarize(self):
        self._materialize_coco_stats()
        gaze_metrics = self.get_metrics()
        gaze_metric_keys = [
            "gaze_point_avg_distance",
            "gaze_point_min_distance",
            "gaze_heatmap_auc",
            "gaze_watch_outside_ap",
        ]

        def _print_metric_block(
            title,
            suffix="",
            l2_metric_name=None,
            suppress_point_distance_metrics=False,
        ):
            print(f"{title}:")
            if l2_metric_name and l2_metric_name in gaze_metrics:
                print(f"  {l2_metric_name}: {gaze_metrics[l2_metric_name]:.6f}")
            for key in gaze_metric_keys:
                if suppress_point_distance_metrics and key in (
                    "gaze_point_avg_distance",
                    "gaze_point_min_distance",
                ):
                    continue
                full_key = f"{key}{suffix}"
                if full_key in gaze_metrics:
                    print(f"  {full_key}: {gaze_metrics[full_key]:.6f}")

        print("GazeMAP:")
        main_name = self.gaze_map_det_metric_name
        print(f"  {main_name}: {gaze_metrics[main_name]:.6f}")
        if self.gaze_map_pair_eval is not None:
            pair_name = self.gaze_map_pair_metric_name
            print(f"  {pair_name}: {gaze_metrics[pair_name]:.6f}")
        if self.use_hungarian_gaze_eval:
            _print_metric_block("Gaze metrics (Hungarian matched)")
        if self.use_coco_greedy_eval:
            _print_metric_block(
                "Gaze metrics (COCO greedy)",
                suffix="_coco",
                l2_metric_name=self.coco_l2_distance_metric_name,
                suppress_point_distance_metrics=self.suppress_coco_point_distance_metrics,
            )
        if self.gazehta_evals:
            print("GazeHTA metrics (EdgeGaze Hungarian matching):")
            for key in (
                "gazehta_auc",
                "gazehta_native_auc",
                "gazehta_avg_distance",
                "gazehta_min_distance",
                "gazehta_map",
                "gazehta_watch_outside_ap",
            ):
                if key in gaze_metrics:
                    print(f"  {key}: {gaze_metrics[key]:.6f}")
        if self.gazehta_gaze_point_sweep_evals:
            sweep_rows = self._gazehta_sweep_rows(gaze_metrics)
            print("GazeHTA gaze-point matcher weight sweep:")
            print(
                tabulate(
                    [
                        [
                            row["weight"],
                            row["map"],
                            row["auc"],
                            row["avg_distance"],
                            row["min_distance"],
                            row["query_change_rate"],
                            row["mean_head_iou"],
                        ]
                        for row in sweep_rows
                    ],
                    headers=[
                        "weight",
                        "mAP",
                        "AUC",
                        "Avg Dist",
                        "Min Dist",
                        "Query change",
                        "Head IoU",
                    ],
                    floatfmt=".6f",
                    tablefmt="pretty",
                )
            )
            self.export_gaze_point_sweep_results(metrics=gaze_metrics)
        for metric_name, metric in self.gaze_map_ignore_aux_evals.items():
            print(
                "Gaze metrics "
                f"(aux ignore, IoU={metric.ignore_iou_threshold:g}):"
            )
            for key in (
                metric_name,
                f"{metric_name}_ignored_predictions",
                f"{metric_name}_ignore_boxes",
            ):
                print(f"  {key}: {gaze_metrics[key]:.6f}")

        if self.coco_evaluator is not None:
            self._summarize_bbox(
                self.coco_evaluator,
                "BBox metrics (standard COCO)",
            )
        if self.coco_evaluator_ignore_aux is not None:
            self._summarize_bbox(
                self.coco_evaluator_ignore_aux,
                "BBox metrics (aux ignore, diagnostic)",
                "### Class-wise Evaluation Metrics (aux ignore) ###",
            )

    def get_metrics(self):
        metrics = self.gaze_map_eval.get_metrics()
        if self.gaze_map_pair_eval is not None:
            metrics.update(self.gaze_map_pair_eval.get_metrics())
        for fn in self.gaze_evals.values():
            metrics.update(fn.get_metrics())
        for fn in self.gazehta_evals.values():
            metrics.update(fn.get_metrics())
        for weight, sweep_metrics in self.gazehta_gaze_point_sweep_evals.items():
            for fn in sweep_metrics.values():
                metrics.update(fn.get_metrics())
            prefix = (
                "gazehta_sweep_w"
                f"{self._gaze_point_sweep_weight_token(weight)}"
            )
            diagnostics = self._gazehta_sweep_diagnostic_metrics(weight)
            metrics.update(
                {
                    f"{prefix}_{name}": value
                    for name, value in diagnostics.items()
                }
            )
        if self.gaze_evals_coco:
            combined_coco_metrics = {}
            for _, fn in self.gaze_evals_coco.items():
                combined_coco_metrics.update(fn.get_metrics())
            if self.coco_l2_distance_metric_name:
                l2_distance = combined_coco_metrics.get("gaze_point_avg_distance")
                if l2_distance is not None:
                    metrics[self.coco_l2_distance_metric_name] = l2_distance
            for k, v in combined_coco_metrics.items():
                if self.suppress_coco_point_distance_metrics and k in (
                    "gaze_point_avg_distance",
                    "gaze_point_min_distance",
                ):
                    continue
                metrics[f"{k}_coco"] = v
        for metric in self.gaze_map_ignore_aux_evals.values():
            metrics.update(metric.get_metrics())
        if self.coco_evaluator is not None and "bbox" in self.coco_evaluator.coco_eval:
            coco_stats = self._get_coco_bbox_stats(self.coco_evaluator)
            metrics["coco_eval_bbox"] = coco_stats
            if coco_stats:
                metrics["bbox_ap"] = coco_stats[0]
                metrics["bbox_ap50"] = coco_stats[1]
                metrics["bbox_ar100"] = coco_stats[8]
        if (
            self.coco_evaluator_ignore_aux is not None
            and "bbox" in self.coco_evaluator_ignore_aux.coco_eval
        ):
            coco_stats = self._get_coco_bbox_stats(self.coco_evaluator_ignore_aux)
            metrics["coco_eval_bbox_ignore_aux"] = coco_stats
            if coco_stats:
                metrics["bbox_ap_ignore_aux"] = coco_stats[0]
                metrics["bbox_ap50_ignore_aux"] = coco_stats[1]
                metrics["bbox_ar100_ignore_aux"] = coco_stats[8]
        return metrics
