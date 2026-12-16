import numpy as np
import torch
import torch.nn.functional as F
from torchmetrics.functional import auroc

from .....core import register
from ._records import mean_recorded_values, synchronize_image_records


def _chong_tolerance_map(size, points, sigma):
    """Binary tolerance region used by Chong et al.'s VideoAttentionTarget
    evaluation (also the official ChildPlay ``eval_on_vat_childplay.py``):
    ``draw_labelmap(zeros(size, size), [x * size, y * size], sigma)`` followed
    by ``> 0``. The Gaussian patch spans ``6 * sigma + 1`` cells and is anchored
    with ``int()`` truncation exactly like the reference implementation, so the
    positive region is a square of that width clipped at the borders."""
    target = np.zeros((size, size), dtype=np.float32)
    patch = 6 * sigma + 1
    for x, y in points:
        px, py = float(x) * size, float(y) * size
        ul = [int(px - 3 * sigma), int(py - 3 * sigma)]
        br = [int(px + 3 * sigma + 1), int(py + 3 * sigma + 1)]
        if ul[0] >= size or ul[1] >= size or br[0] < 0 or br[1] < 0:
            continue
        grid = np.arange(0, patch, 1, dtype=np.float32)
        gx, gy = np.meshgrid(grid, grid)
        centre = patch // 2
        gaussian = np.exp(-((gx - centre) ** 2 + (gy - centre) ** 2) / (2 * sigma**2))
        g_x = max(0, -ul[0]), min(br[0], size) - ul[0]
        g_y = max(0, -ul[1]), min(br[1], size) - ul[1]
        img_x = max(0, ul[0]), min(br[0], size)
        img_y = max(0, ul[1]), min(br[1], size)
        target[img_y[0] : img_y[1], img_x[0] : img_x[1]] += gaussian[
            g_y[0] : g_y[1], g_x[0] : g_x[1]
        ]
    return torch.from_numpy((target > 0).astype(np.int64))


@register()
class GazeHeatmapNativeAUC:
    """AUC computed the way a benchmark's *own* evaluation code does it, for
    datasets whose official AUC differs from the pixel-level GazeFollow/GazeHTA
    definition used by ``GazeHeatmapAUC``.

    protocol="gaussian_tolerance"
        VideoAttentionTarget / ChildPlay official protocol: the prediction is
        scored on the ``gaze_heatmap_size`` grid against a binary tolerance
        region obtained by drawing a sigma-3 Gaussian at the ground-truth point
        and thresholding at zero (idiap/geomgaze ``eval_on_vat_childplay.py``).
    protocol="grid"
        GOO official protocol (upeee/GOO-GAZE2021 ``evaluate_chong.py``): the
        prediction is bilinearly resized to a ``grid_size`` x ``grid_size`` map
        and scored against a one-hot cell holding the ground-truth point.

    Like the other GazeHTA-style metrics this is GT-anchored: it is evaluated
    on matched instances that carry an in-frame gaze point, averaged per
    person over the whole split.
    """

    PROTOCOLS = ("gaussian_tolerance", "grid")

    def __init__(
        self,
        gaze_heatmap_size: int = 64,
        protocol: str = "gaussian_tolerance",
        tolerance_sigma: int = 3,
        grid_size: int = 5,
        metric_name: str = "gazehta_native_auc",
    ):
        super().__init__()
        if protocol not in self.PROTOCOLS:
            raise ValueError(
                f"protocol must be one of {self.PROTOCOLS}, got {protocol!r}"
            )
        self.gaze_heatmap_size = gaze_heatmap_size
        self.protocol = protocol
        self.tolerance_sigma = int(tolerance_sigma)
        self.grid_size = int(grid_size)
        self.metric_name = metric_name
        self.records = {}

    def reset_metrics(self):
        self.records = {}

    def synchronize_between_processes(self):
        self.records = synchronize_image_records(self.records)

    def get_metrics(self):
        return {self.metric_name: mean_recorded_values(self.records)}

    def _score(self, pred_heatmap, points):
        if self.protocol == "gaussian_tolerance":
            target = _chong_tolerance_map(
                self.gaze_heatmap_size, points.tolist(), self.tolerance_sigma
            ).to(pred_heatmap.device)
            pred = pred_heatmap
        else:
            pred = F.interpolate(
                pred_heatmap[None, None].float(),
                size=(self.grid_size, self.grid_size),
                mode="bilinear",
                align_corners=False,
            )[0, 0]
            target = torch.zeros(
                (self.grid_size, self.grid_size),
                dtype=torch.int64,
                device=pred.device,
            )
            for x, y in points.tolist():
                col = min(int(float(x) * self.grid_size), self.grid_size - 1)
                row = min(int(float(y) * self.grid_size), self.grid_size - 1)
                target[row, col] = 1
        if target.sum() == 0:
            return None
        return auroc(pred.flatten(), target.flatten(), task="binary").item()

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
                value = self._score(pred_heatmap, points)
                if value is not None:
                    image_values.append(value)
            self.records[int(target["image_id"].item())] = image_values
