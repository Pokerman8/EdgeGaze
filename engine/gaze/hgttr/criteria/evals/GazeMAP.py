import torch
from torchmetrics import MeanMetric, SumMetric

from ...utils import box_ops
from ...utils.gaze_ops import get_heatmap_peak_coords, get_l2_dist
from .....core import register


@register()
class GazeMAP:
    def __init__(
        self,
        gaze_heatmap_size: int = 64,
        iou_threshold: float = 0.5,
        l2_threshold: float = 0.15,
        face_score_threshold: float = 0.5,
        use_face_class_head: bool = False,
        score_source: str = "det",
        metric_name: str = "gaze_map",
        ignore_box_key: str | None = None,
        ignore_iou_threshold: float = 0.5,
    ):
        if not 0.0 <= face_score_threshold <= 1.0:
            raise ValueError("face_score_threshold must be in [0, 1]")
        if not 0.0 <= ignore_iou_threshold <= 1.0:
            raise ValueError("ignore_iou_threshold must be in [0, 1]")
        if score_source not in ("det", "pair"):
            raise ValueError("score_source must be 'det' or 'pair'")
        if score_source == "pair" and use_face_class_head:
            raise ValueError(
                "score_source='pair' is incompatible with use_face_class_head"
            )
        self.gaze_heatmap_size = gaze_heatmap_size
        self.iou_threshold = iou_threshold
        self.l2_threshold = l2_threshold
        self.face_score_threshold = face_score_threshold
        self.use_face_class_head = use_face_class_head
        self.score_source = score_source
        self.metric_name = metric_name
        self.ignore_box_key = ignore_box_key
        self.ignore_iou_threshold = ignore_iou_threshold
        self.metric = MeanMetric()
        self.ignored_predictions_metric = (
            SumMetric() if ignore_box_key is not None else None
        )
        self.ignore_boxes_metric = SumMetric() if ignore_box_key is not None else None

    def reset_metrics(self):
        self.metric.reset()
        if self.ignored_predictions_metric is not None:
            self.ignored_predictions_metric.reset()
            self.ignore_boxes_metric.reset()

    def synchronize_between_processes(self):
        # TorchMetrics synchronizes its states when compute() is called.
        pass

    def get_metrics(self):
        metrics = {self.metric_name: self.metric.compute().item()}
        if self.ignored_predictions_metric is not None:
            metrics[f"{self.metric_name}_ignored_predictions"] = (
                self.ignored_predictions_metric.compute().item()
            )
            metrics[f"{self.metric_name}_ignore_boxes"] = (
                self.ignore_boxes_metric.compute().item()
            )
        return metrics

    @torch.no_grad()
    def __call__(self, outputs, targets, indices=None, **kwargs):
        del indices, kwargs
        if self.metric.device != outputs["pred_logits"].device:
            self.metric = self.metric.to(outputs["pred_logits"].device)
            if self.ignored_predictions_metric is not None:
                self.ignored_predictions_metric = self.ignored_predictions_metric.to(
                    outputs["pred_logits"].device
                )
                self.ignore_boxes_metric = self.ignore_boxes_metric.to(
                    outputs["pred_logits"].device
                )

        pred_bboxes = outputs["pred_boxes"]
        pred_logits = outputs["pred_logits"]
        pred_gaze_heatmap = outputs["pred_gaze_heatmap"]
        if self.use_face_class_head:
            pred_face_logits = outputs["pred_face_logits"]
            pred_faces = pred_face_logits.argmax(dim=-1) == 0
            pred_scores = pred_face_logits[..., 0]
        else:
            det_scores = pred_logits.squeeze(-1).sigmoid()
            if self.score_source == "pair":
                pred_scores = (
                    det_scores
                    * outputs["pred_gaze_quality"].squeeze(-1).sigmoid()
                )
            else:
                pred_scores = det_scores
            # The entry gate always uses the detection score: a prediction must
            # not escape FP accounting by self-reporting low gaze quality.
            pred_faces = det_scores > self.face_score_threshold

        tgt_bboxes = []
        tgt_gaze_points = []
        tgt_gaze_points_padding = []
        tgt_ignore_bboxes = []
        for target in targets:
            if not torch.all(target["labels"] == 0):
                raise ValueError("GazeMAP supports face targets at class index 0")
            has_gaze_gt = target["has_gaze_gt"].bool()
            tgt_bboxes.append(target["boxes"][has_gaze_gt])
            tgt_gaze_points.append(target["gaze_points"][has_gaze_gt])
            tgt_gaze_points_padding.append(
                target["gaze_points_padding"][has_gaze_gt]
            )
            if self.ignore_box_key is None:
                tgt_ignore_bboxes.append(target["boxes"].new_empty((0, 4)))
            else:
                if self.ignore_box_key not in target:
                    raise KeyError(
                        "GazeMAP ignore mode requires "
                        f"target[{self.ignore_box_key!r}]"
                    )
                ignore_boxes = target[self.ignore_box_key]
                if ignore_boxes.ndim != 2 or ignore_boxes.shape[-1] != 4:
                    raise ValueError(
                        f"target[{self.ignore_box_key!r}] must have shape [N, 4]"
                    )
                tgt_ignore_bboxes.append(ignore_boxes)

        for batch_idx in range(pred_bboxes.shape[0]):
            face_mask = pred_faces[batch_idx]
            scores = pred_scores[batch_idx][face_mask]
            boxes = pred_bboxes[batch_idx][face_mask]
            heatmaps = pred_gaze_heatmap[batch_idx][face_mask]
            sorted_indices = torch.argsort(
                scores,
                descending=True,
            )
            boxes = boxes[sorted_indices]
            heatmaps = heatmaps[sorted_indices]
            target_boxes = tgt_bboxes[batch_idx]
            target_gaze_points = tgt_gaze_points[batch_idx]
            target_gaze_padding = tgt_gaze_points_padding[batch_idx]
            ignore_boxes = tgt_ignore_bboxes[batch_idx]
            ignore_boxes_xyxy = box_ops.box_cxcywh_to_xyxy(ignore_boxes)
            if self.ignore_boxes_metric is not None:
                self.ignore_boxes_metric.update(ignore_boxes.shape[0])

            num_predictions = boxes.shape[0]
            num_targets = target_boxes.shape[0]
            true_positives = torch.zeros(
                num_predictions,
                device=pred_logits.device,
            )
            false_positives = torch.zeros_like(true_positives)
            ignored_predictions = torch.zeros(
                num_predictions,
                dtype=torch.bool,
                device=pred_logits.device,
            )

            for pred_idx in range(num_predictions):
                pred_box = box_ops.box_cxcywh_to_xyxy(
                    boxes[pred_idx].unsqueeze(0)
                )
                pred_heatmap = heatmaps[pred_idx].reshape(
                    self.gaze_heatmap_size,
                    self.gaze_heatmap_size,
                )
                best_iou = 0.0
                overlaps_official_target = False

                for target_idx in range(num_targets):
                    target_box = box_ops.box_cxcywh_to_xyxy(
                        target_boxes[target_idx].unsqueeze(0)
                    )
                    iou, _ = box_ops.box_iou(target_box, pred_box)
                    if iou < self.iou_threshold:
                        continue
                    overlaps_official_target = True

                    gaze_x, gaze_y = get_heatmap_peak_coords(pred_heatmap)
                    pred_gaze = (
                        torch.tensor(
                            [gaze_x, gaze_y],
                            device=pred_heatmap.device,
                        )
                        / pred_heatmap.shape[0]
                    ).unsqueeze(0)
                    mean_target_gaze = torch.mean(
                        target_gaze_points[target_idx][
                            ~target_gaze_padding[target_idx]
                        ],
                        dim=0,
                    ).unsqueeze(0)
                    l2_distance = get_l2_dist(mean_target_gaze, pred_gaze)
                    if l2_distance > self.l2_threshold:
                        continue

                    if iou > best_iou:
                        best_iou = iou

                if best_iou >= self.iou_threshold:
                    true_positives[pred_idx] = 1
                elif overlaps_official_target:
                    false_positives[pred_idx] = 1
                elif ignore_boxes_xyxy.shape[0] > 0:
                    ignore_ious, _ = box_ops.box_iou(ignore_boxes_xyxy, pred_box)
                    if torch.any(ignore_ious >= self.ignore_iou_threshold):
                        ignored_predictions[pred_idx] = True
                    else:
                        false_positives[pred_idx] = 1
                else:
                    false_positives[pred_idx] = 1

            true_positives = true_positives[~ignored_predictions]
            false_positives = false_positives[~ignored_predictions]
            if self.ignored_predictions_metric is not None:
                self.ignored_predictions_metric.update(ignored_predictions.sum())
            cumulative_tp = torch.cumsum(true_positives, dim=0)
            cumulative_fp = torch.cumsum(false_positives, dim=0)
            precision = cumulative_tp / (cumulative_tp + cumulative_fp)
            recall = cumulative_tp / num_targets

            ap = torch.tensor(0.0, device=pred_logits.device)
            for threshold in torch.linspace(
                0,
                1,
                11,
                device=pred_logits.device,
            ):
                mask = recall >= threshold
                if mask.any():
                    ap += torch.max(precision[mask])

            self.metric(ap / 11)
