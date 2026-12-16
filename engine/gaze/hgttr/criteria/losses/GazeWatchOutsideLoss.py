import torch
import torch.nn as nn
import torch.nn.functional as F

from .....core import register


@register()
class GazeWatchOutsideLoss(nn.Module):
    def __init__(self, loss_weight: int = 1):
        super().__init__()

        self.loss_weight = loss_weight

    def forward(self, outputs, targets, indices, **kwargs):
        idx = kwargs["src_permutation_idx"]
        if idx[0].numel() == 0:
            return outputs["pred_gaze_watch_outside"].sum() * 0

        tgt_watch_outside = torch.cat(
            [t["gaze_watch_outside"][i] for t, (_, i) in zip(targets, indices)], dim=0
        ).view(-1)
        pred_watch_outside = outputs["pred_gaze_watch_outside"][idx].view(-1)

        loss = F.binary_cross_entropy_with_logits(
            pred_watch_outside,
            tgt_watch_outside.float(),
            reduction="sum",
        )
        return loss / kwargs["num_boxes"] * self.loss_weight
