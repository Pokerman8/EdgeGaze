import torch
import torch.nn as nn
import torch.nn.functional as F

from .....core import register


@register()
class LabelLoss(nn.Module):
    def __init__(
        self,
        loss_weight: int = 1,
    ):
        super().__init__()

        self.loss_weight = loss_weight

    def forward(self, outputs, targets, indices, **kwargs):
        src_logits = outputs["pred_logits"]
        target_classes = torch.zeros(
            src_logits.shape,
            dtype=src_logits.dtype,
            device=src_logits.device,
        )

        for batch_idx, (src_idx, _) in enumerate(indices):
            if len(src_idx) == 0:
                continue
            target_classes[batch_idx, src_idx, 0] = 1.0

        loss = F.binary_cross_entropy_with_logits(src_logits, target_classes)
        return loss * self.loss_weight
