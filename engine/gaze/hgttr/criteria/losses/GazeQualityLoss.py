import torch
import torch.nn as nn
import torch.nn.functional as F

from .....core import register


@register()
class GazeQualityLoss(nn.Module):
    """BCE on the gaze-quality head: the binary target is whether the decoded
    heatmap peak lands within `l2_threshold` (normalized L2) of the mean GT
    gaze point. The target is computed under no_grad; the head input is not
    detached, so gradients also shape the shared query features.

    With `negative_weight` > 0, unmatched queries are supervised toward
    q* = 0, each weighted by its detached detection score so the signal
    concentrates on high-score queries (the future false positives) instead
    of flooding the loss with background queries."""

    def __init__(
        self,
        loss_weight: float = 1.0,
        gaze_heatmap_size: int = 64,
        l2_threshold: float = 0.15,
        negative_weight: float = 0.0,
    ):
        super().__init__()
        self.loss_weight = loss_weight
        self.gaze_heatmap_size = gaze_heatmap_size
        self.l2_threshold = l2_threshold
        self.negative_weight = negative_weight

    def forward(self, outputs, targets, indices, **kwargs):
        if "pred_gaze_quality" not in outputs:
            raise KeyError(
                "GazeQualityLoss requires outputs['pred_gaze_quality']; "
                "enable EdgeGazeTransformer.use_gaze_quality_head"
            )
        idx = kwargs["src_permutation_idx"]
        pred_quality = outputs["pred_gaze_quality"]
        loss = self._matched_term(outputs, targets, indices, idx, pred_quality)
        if self.negative_weight:
            loss = loss + self.negative_weight * self._negative_term(
                outputs, idx, pred_quality
            )
        return loss / kwargs["num_boxes"] * self.loss_weight

    def _matched_term(self, outputs, targets, indices, idx, pred_quality):
        if idx[0].numel() == 0:
            return pred_quality.sum() * 0

        tgt_watch_outside = torch.cat(
            [t["gaze_watch_outside"][i] for t, (_, i) in zip(targets, indices)],
            dim=0,
        ).view(-1)
        inside_mask = tgt_watch_outside == 0
        if not inside_mask.any():
            return pred_quality.sum() * 0

        with torch.no_grad():
            size = self.gaze_heatmap_size
            heatmaps = outputs["pred_gaze_heatmap"][idx].reshape(
                -1, size * size
            )[inside_mask]
            peak_idx = heatmaps.argmax(dim=-1)
            # Same decode convention as get_heatmap_peak_coords: x=col, y=row.
            peak_xy = (
                torch.stack((peak_idx % size, peak_idx // size), dim=-1).float()
                / size
            )

            tgt_points = torch.cat(
                [t["gaze_points"][i] for t, (_, i) in zip(targets, indices)],
                dim=0,
            )[inside_mask]
            valid = ~torch.cat(
                [
                    t["gaze_points_padding"][i]
                    for t, (_, i) in zip(targets, indices)
                ],
                dim=0,
            )[inside_mask]
            valid = valid.to(tgt_points.dtype)
            mean_gt = (tgt_points * valid.unsqueeze(-1)).sum(1) / valid.sum(
                1
            ).clamp_min(1).unsqueeze(-1)
            dist = torch.linalg.vector_norm(peak_xy.to(mean_gt) - mean_gt, dim=-1)
            q_star = (dist <= self.l2_threshold).to(pred_quality.dtype)

        pred = pred_quality[idx].view(-1)[inside_mask]
        return F.binary_cross_entropy_with_logits(pred, q_star, reduction="sum")

    def _negative_term(self, outputs, idx, pred_quality):
        unmatched = torch.ones(
            pred_quality.shape[:2],
            dtype=torch.bool,
            device=pred_quality.device,
        )
        unmatched[idx] = False
        pred = pred_quality.squeeze(-1)[unmatched]
        with torch.no_grad():
            # Same score convention as GazeMAP: the eval-time entry gate and
            # ranking read sigmoid(pred_logits). Detached so this loss cannot
            # lower s_det to dodge the penalty.
            weights = outputs["pred_logits"].squeeze(-1).sigmoid()[unmatched]
        return F.binary_cross_entropy_with_logits(
            pred, torch.zeros_like(pred), weight=weights, reduction="sum"
        )
