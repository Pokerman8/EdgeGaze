import torch
import torch.nn as nn

from ..core import register
from .hgttr.utils.gaze_ops import get_heatmap_peak_coords


@register()
class GazePostProcessor(nn.Module):
    def __init__(self, gaze_heatmap_size: int = 64):
        super().__init__()
        self.gaze_heatmap_size = gaze_heatmap_size

    @torch.no_grad()
    def forward(self, outputs, target_sizes=None):
        pred_heatmaps = outputs["pred_gaze_heatmap"].reshape(
            outputs["pred_gaze_heatmap"].shape[0],
            outputs["pred_gaze_heatmap"].shape[1],
            self.gaze_heatmap_size,
            self.gaze_heatmap_size,
        )

        results = []
        for batch_idx in range(pred_heatmaps.shape[0]):
            batch_outputs = {k: v[batch_idx] for k, v in outputs.items() if k != "aux_outputs"}
            gaze_points = []
            for heatmap in pred_heatmaps[batch_idx]:
                gaze_x, gaze_y = get_heatmap_peak_coords(heatmap)
                gaze_points.append(
                    heatmap.new_tensor(
                        [gaze_x / self.gaze_heatmap_size, gaze_y / self.gaze_heatmap_size]
                    )
                )
            batch_outputs["pred_gaze_points"] = torch.stack(gaze_points)
            results.append(batch_outputs)

        return results
