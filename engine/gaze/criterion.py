from collections import OrderedDict

import torch
from torch import nn

from ..core import register
from ..misc.dist_utils import get_world_size, is_dist_available_and_initialized
from .hgttr.criteria.losses.BoxesLoss import BoxesLoss
from .hgttr.criteria.losses.GazeHeatmapLoss import GazeHeatmapLoss
from .hgttr.criteria.losses.GazeWatchOutsideLoss import GazeWatchOutsideLoss
from .hgttr.criteria.losses.LabelLoss import LabelLoss
from .match_utils import count_supervised_targets, filter_matched_indices


@register()
class GazeCriterion(nn.Module):
    __inject__ = ["matcher"]

    def __init__(
        self,
        matcher: nn.Module,
        gaze_heatmap_size: int = 64,
        loss_bbox_weight: float = 2,
        loss_bbox_l1_weight: float = 1,
        loss_bbox_giou_weight: float = 2.5,
        loss_label_weight: float = 1,
        loss_gaze_heatmap_weight: float = 2,
        loss_gaze_heatmap_type: str = "mse",
        loss_gaze_heatmap_temperature: float = 1.0,
        loss_gaze_coord_weight: float = 0.0,
        loss_gaze_coord_type: str = "l1",
        loss_gaze_coord_target: str = "mean",
        loss_gaze_watch_outside_weight: float = 1,
        use_unified_gaze_field: bool = False,
    ):
        super().__init__()

        self.matcher = matcher
        self.use_unified_gaze_field = use_unified_gaze_field
        losses = OrderedDict(
            [
                (
                    "loss_bbox",
                    BoxesLoss(
                        loss_l1_weight=loss_bbox_l1_weight,
                        loss_giou_weight=loss_bbox_giou_weight,
                        loss_weight=loss_bbox_weight,
                    ),
                ),
                ("loss_label", LabelLoss(loss_weight=loss_label_weight)),
                (
                    "loss_gaze_heatmap",
                    GazeHeatmapLoss(
                        loss_weight=loss_gaze_heatmap_weight,
                        gaze_heatmap_size=gaze_heatmap_size,
                        loss_type=loss_gaze_heatmap_type,
                        softmax_temperature=loss_gaze_heatmap_temperature,
                        coord_loss_weight=loss_gaze_coord_weight,
                        coord_loss_type=loss_gaze_coord_type,
                        coord_target=loss_gaze_coord_target,
                        outside_bin=use_unified_gaze_field,
                    ),
                ),
            ]
        )
        if not use_unified_gaze_field:
            losses["loss_gaze_watch_outside"] = GazeWatchOutsideLoss(
                loss_weight=loss_gaze_watch_outside_weight
            )
        self.losses = nn.ModuleDict(losses)
        self.det_loss_names = ("loss_bbox", "loss_label")
        self.main_loss_names = tuple(losses.keys())

    @staticmethod
    def _get_src_permutation_idx(indices):
        batch_idx = torch.cat(
            [torch.full_like(src, i) for i, (src, _) in enumerate(indices)]
        )
        src_idx = torch.cat([src for (src, _) in indices])
        return batch_idx, src_idx

    def forward(self, outputs, targets, **kwargs):
        losses = {}
        outputs_without_aux = {
            k: v
            for k, v in outputs.items()
            if k not in ("aux_outputs", "enc_aux_outputs", "pre_outputs")
        }
        losses.update(
            self._compute_loss_group(
                outputs_without_aux,
                targets,
                self.main_loss_names,
            )
        )

        if "aux_outputs" in outputs:
            for i, aux_outputs in enumerate(outputs["aux_outputs"]):
                losses.update(
                    self._compute_loss_group(
                        aux_outputs,
                        targets,
                        self.main_loss_names,
                        suffix=f"_{i}",
                    )
                )

        if "pre_outputs" in outputs:
            losses.update(
                self._compute_loss_group(
                    outputs["pre_outputs"],
                    targets,
                    self.det_loss_names,
                    suffix="_pre",
                )
            )

        if "enc_aux_outputs" in outputs:
            for i, aux_outputs in enumerate(outputs["enc_aux_outputs"]):
                losses.update(
                    self._compute_loss_group(
                        aux_outputs,
                        targets,
                        self.det_loss_names,
                        suffix=f"_enc_{i}",
                    )
                )

        return losses

    def _compute_loss_group(self, outputs, targets, loss_names, suffix=""):
        all_indices = self.matcher(outputs, targets)
        device = next(iter(outputs.values())).device

        losses = {}
        for loss_name in loss_names:
            if loss_name == "loss_gaze_heatmap":
                mask_key = (
                    ("has_gaze_gt", "has_outside_gt")
                    if self.use_unified_gaze_field
                    else "has_gaze_gt"
                )
            elif loss_name == "loss_gaze_watch_outside":
                mask_key = "has_outside_gt"
            else:
                mask_key = None

            if mask_key is None:
                indices = all_indices
                num_boxes = torch.as_tensor(
                    sum(len(t["labels"]) for t in targets),
                    dtype=torch.float32,
                    device=device,
                )
            else:
                indices = filter_matched_indices(all_indices, targets, mask_key)
                num_boxes = count_supervised_targets(targets, mask_key, device).squeeze(0)
            if is_dist_available_and_initialized():
                torch.distributed.all_reduce(num_boxes)
            num_boxes = (num_boxes / get_world_size()).clamp_min(1.0)
            src_permutation_idx = self._get_src_permutation_idx(indices)
            loss_fn = self.losses[loss_name]
            loss = loss_fn(
                outputs,
                targets,
                indices,
                src_permutation_idx=src_permutation_idx,
                num_boxes=num_boxes,
            )
            if loss is None:
                continue
            if isinstance(loss, dict):
                losses.update({f"{k}{suffix}": v for k, v in loss.items()})
            else:
                losses[f"{loss_name}{suffix}"] = loss

        return losses
