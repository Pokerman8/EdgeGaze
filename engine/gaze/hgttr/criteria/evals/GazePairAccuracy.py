import torch

from ...utils.gaze_ops import get_heatmap_peak_coords, get_l2_dist
from .....core import register
from .....edgecrafter import box_ops
from ._records import mean_recorded_values, synchronize_image_records


@register()
class GazePairAccuracy:
    """GazeHTA-protocol head-target pair hit rate (their reported "mAP").

    GT-anchored: for each matched GT instance, a hit requires IoU > 0.5
    with the GT head box, plus normalized gaze L2 distance < 0.15 for
    in-frame targets. Unmatched predictions carry no penalty.
    """

    def __init__(
        self,
        gaze_heatmap_size: int = 64,
        iou_threshold: float = 0.5,
        l2_threshold: float = 0.15,
        metric_name: str = "gaze_pair_accuracy",
    ):
        super().__init__()

        self.gaze_heatmap_size = gaze_heatmap_size
        self.iou_threshold = iou_threshold
        self.l2_threshold = l2_threshold
        self.metric_name = metric_name
        self.records = {}

    def reset_metrics(self):
        self.records = {}

    def synchronize_between_processes(self):
        self.records = synchronize_image_records(self.records)

    def get_metrics(self):
        return {
            self.metric_name: mean_recorded_values(self.records),
        }

    @torch.no_grad()
    def __call__(self, outputs, targets, indices, **kwargs):
        for batch_idx, (target, (src_indices, target_indices)) in enumerate(
            zip(targets, indices)
        ):
            image_values = []
            for src_idx, target_idx in zip(src_indices, target_indices):
                pred_box = box_ops.box_cxcywh_to_xyxy(
                    outputs["pred_boxes"][batch_idx, src_idx].unsqueeze(0)
                )
                target_box = box_ops.box_cxcywh_to_xyxy(
                    target["boxes"][target_idx].unsqueeze(0)
                )
                iou, _ = box_ops.box_iou(pred_box, target_box)
                hit = iou.item() > self.iou_threshold

                watch_outside = bool(target["gaze_watch_outside"][target_idx].item())
                if hit and not watch_outside:
                    pred_heatmap = outputs["pred_gaze_heatmap"][
                        batch_idx, src_idx
                    ].reshape(self.gaze_heatmap_size, self.gaze_heatmap_size)
                    pred_x, pred_y = get_heatmap_peak_coords(pred_heatmap)
                    pred_point = (
                        pred_heatmap.new_tensor([pred_x, pred_y])
                        / pred_heatmap.shape[0]
                    )
                    padding = target["gaze_points_padding"][target_idx].bool()
                    points = target["gaze_points"][target_idx][~padding]
                    if len(points) == 0:
                        raise ValueError(
                            "in-frame instances require a valid gaze point"
                        )
                    distance = get_l2_dist(
                        points.mean(dim=0, keepdim=True),
                        pred_point[None],
                    ).item()
                    hit = distance < self.l2_threshold

                image_values.append(float(hit))
            self.records[int(target["image_id"].item())] = image_values
