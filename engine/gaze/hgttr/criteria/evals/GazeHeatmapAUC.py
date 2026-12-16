import torch
import torchvision.transforms.functional as TF
from torchmetrics.functional import auroc

from ...utils.gaze_ops import get_multi_hot_map
from .....core import register
from ._records import mean_recorded_values, synchronize_image_records


@register()
class GazeHeatmapAUC:
    def __init__(
        self,
        gaze_heatmap_size: int = 64,
        metric_name: str = "gaze_heatmap_auc",
    ):
        super().__init__()

        self.gaze_heatmap_size = gaze_heatmap_size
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
                pred_heatmap = outputs["pred_gaze_heatmap"][batch_idx, src_idx].reshape(
                    self.gaze_heatmap_size,
                    self.gaze_heatmap_size,
                )
                padding = target["gaze_points_padding"][target_idx].bool()
                points = target["gaze_points"][target_idx][~padding]
                if len(points) == 0:
                    raise ValueError("has_gaze_gt=True requires a valid gaze point")
                img_height, img_width = map(int, target["img_size"][target_idx].tolist())
                pred_scaled = TF.resize(
                    pred_heatmap[None],
                    (img_height, img_width),
                ).squeeze(0)
                target_scaled = get_multi_hot_map(
                    points,
                    (img_height, img_width),
                    device=pred_scaled.device,
                )
                image_values.append(
                    auroc(
                        pred_scaled.flatten(),
                        target_scaled.flatten(),
                        task="binary",
                    ).item()
                )
            self.records[int(target["image_id"].item())] = image_values
