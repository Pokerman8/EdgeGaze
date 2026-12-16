"""
EdgeCrafter: Compact ViTs for Edge Dense Prediction via Task-Specialized Distillation
Copyright (c) 2026 The EdgeCrafter Authors. All Rights Reserved.
---------------------------------------------------------------------------------
Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved
Modules to compute the matching cost and solve the corresponding LSAP.

Copyright (c) 2024 The D-FINE Authors All Rights Reserved.
"""

from copy import deepcopy
from typing import Dict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment

from ..core import register
from .box_ops import (batch_dice_loss, batch_sigmoid_ce_loss,
                      box_cxcywh_to_xyxy, generalized_box_iou)
from .segmentation_head import point_sample


def _concatenate_supervision_mask(targets, key, device):
    masks = []
    for target in targets:
        if key not in target or target[key].ndim != 1:
            raise ValueError(f"each target must contain a one-dimensional {key!r} mask")
        if len(target[key]) != len(target["boxes"]):
            raise ValueError(f"target[{key!r}] must align with target['boxes']")
        masks.append(target[key].bool())
    return torch.cat(masks).to(device=device)


def _concatenate_mean_gaze_points(targets, device, dtype):
    """Return one mean, valid gaze point per target.

    Padded annotations and targets without gaze supervision are replaced before
    the pairwise distance is computed.  This is important because auxiliary
    targets may use NaNs or other sentinel values for their dummy gaze points.
    """
    means = []
    for target in targets:
        if "gaze_points" not in target or "gaze_points_padding" not in target:
            raise ValueError(
                "each target must contain 'gaze_points' and "
                "'gaze_points_padding' when cost_gaze_point is enabled"
            )

        points = target["gaze_points"]
        padding = target["gaze_points_padding"]
        if points.ndim != 3 or points.shape[-1] != 2:
            raise ValueError(
                "target['gaze_points'] must have shape "
                "[num_targets, num_points, 2]"
            )
        if padding.shape != points.shape[:-1]:
            raise ValueError(
                "target['gaze_points_padding'] must align with "
                "target['gaze_points']"
            )
        if len(points) != len(target["boxes"]):
            raise ValueError(
                "target['gaze_points'] must align with target['boxes']"
            )

        points = points.to(device=device, dtype=dtype)
        valid_points = ~padding.to(device=device, dtype=torch.bool)
        has_gaze_gt = target["has_gaze_gt"].to(device=device, dtype=torch.bool)
        if has_gaze_gt.ndim != 1 or len(has_gaze_gt) != len(points):
            raise ValueError(
                "target['has_gaze_gt'] must be one-dimensional and align "
                "with target['boxes']"
            )

        valid_counts = valid_points.sum(dim=1)
        if torch.any(has_gaze_gt & (valid_counts == 0)):
            raise ValueError("has_gaze_gt=True requires at least one valid gaze point")

        safe_points = torch.where(
            valid_points.unsqueeze(-1),
            points,
            torch.zeros_like(points),
        )
        target_means = safe_points.sum(dim=1) / valid_counts.clamp_min(1).unsqueeze(-1)
        target_means = torch.where(
            has_gaze_gt.unsqueeze(-1),
            target_means,
            torch.zeros_like(target_means),
        )
        if not torch.isfinite(target_means[has_gaze_gt]).all():
            raise ValueError("valid target gaze points must be finite")
        means.append(target_means)

    return torch.cat(means, dim=0)


@register()
class HungarianMatcher(nn.Module):
    """This class computes an assignment between the targets and the predictions of the network

    For efficiency reasons, the targets don't include the no_object. Because of this, in general,
    there are more predictions than targets. In this case, we do a 1-to-1 matching of the best predictions,
    while the others are un-matched (and thus treated as non-objects).
    """

    __share__ = [
        "use_focal_loss",
    ]

    def __init__(self, weight_dict, use_focal_loss=False, alpha=0.25, gamma=2.0,
                 mask_point_sample_ratio=None, stage2_weight_dict=None,
                 switch_epoch=None, gaze_heatmap_cost_type="mse",
                 gaze_heatmap_size=64,
                 gaze_heatmap_cost_include_outside=False,
                 class_cost_type="ecdet", **kwargs):
        """Creates the matcher

        Params:
            cost_class: This is the relative weight of the classification error in the matching cost
            cost_bbox: This is the relative weight of the L1 error of the bounding box coordinates in the matching cost
            cost_giou: This is the relative weight of the giou loss of the bounding box in the matching cost
        """
        super().__init__()

        self.use_focal_loss = use_focal_loss
        self.alpha = alpha
        self.gamma = gamma
        self.mask_point_sample_ratio = mask_point_sample_ratio
        self.stage1_weight_dict = deepcopy(weight_dict)
        self.stage2_weight_dict = (
            deepcopy(stage2_weight_dict) if stage2_weight_dict is not None else None
        )
        self.switch_epoch = switch_epoch
        self.gaze_heatmap_cost_type = gaze_heatmap_cost_type
        self.gaze_heatmap_size = gaze_heatmap_size
        self.gaze_heatmap_cost_include_outside = bool(
            gaze_heatmap_cost_include_outside
        )
        if class_cost_type not in ("ecdet", "face_softmax"):
            raise ValueError(
                "class_cost_type must be either 'ecdet' or 'face_softmax'"
            )
        self.class_cost_type = class_cost_type
        self._apply_weight_dict(self.stage1_weight_dict)

    def _apply_weight_dict(self, weight_dict):
        self.cost_class = weight_dict.get("cost_class", 0)
        self.cost_bbox = weight_dict.get("cost_bbox", 0)
        self.cost_giou = weight_dict.get("cost_giou", 0)
        self.cost_gaze_heatmap = weight_dict.get("cost_gaze_heatmap", 0)
        self.cost_gaze_point = weight_dict.get("cost_gaze_point", 0)
        self.cost_gaze_watch_outside = weight_dict.get("cost_gaze_watch_outside", 0)

        if self.mask_point_sample_ratio:
            self.cost_mask_ce = weight_dict.get("cost_mask_ce", 0)
            self.cost_mask_dice = weight_dict.get("cost_mask_dice", 0)

        assert (
            self.cost_class != 0
            or self.cost_bbox != 0
            or self.cost_giou != 0
            or self.cost_gaze_heatmap != 0
            or self.cost_gaze_point != 0
            or self.cost_gaze_watch_outside != 0
        ), "all costs cant be 0"

    def set_epoch(self, epoch: int):
        if (
            self.stage2_weight_dict is not None
            and self.switch_epoch is not None
            and epoch >= self.switch_epoch
        ):
            self._apply_weight_dict(self.stage2_weight_dict)
        else:
            self._apply_weight_dict(self.stage1_weight_dict)

    @torch.no_grad()
    def forward(
        self,
        outputs: Dict[str, torch.Tensor],
        targets,
        return_topk=False,
        cost_gaze_point_override=None,
    ):
        """Performs the matching

        Params:
            outputs: This is a dict that contains at least these entries:
                 "pred_logits": Tensor of dim [batch_size, num_queries, num_classes] with the classification logits
                 "pred_boxes": Tensor of dim [batch_size, num_queries, 4] with the predicted box coordinates

            targets: This is a list of targets (len(targets) = batch_size), where each target is a dict containing:
                 "labels": Tensor of dim [num_target_boxes] (where num_target_boxes is the number of ground-truth
                           objects in the target) containing the class labels
                 "boxes": Tensor of dim [num_target_boxes, 4] containing the target box coordinates

        Returns:
            A list of size batch_size, containing tuples of (index_i, index_j) where:
                - index_i is the indices of the selected predictions (in order)
                - index_j is the indices of the corresponding selected targets (in order)
            For each batch element, it holds:
                len(index_i) = len(index_j) = min(num_queries, num_target_boxes)
        """
        bs, num_queries = outputs["pred_logits"].shape[:2]

        # We flatten to compute the cost matrices in a batch
        if self.class_cost_type == "face_softmax":
            if "pred_face_logits" not in outputs:
                raise KeyError(
                    "pred_face_logits is required when "
                    "class_cost_type='face_softmax'"
                )
            out_prob = F.softmax(
                outputs["pred_face_logits"].flatten(0, 1), dim=-1
            )
        elif self.use_focal_loss:
            out_prob = F.sigmoid(outputs["pred_logits"].flatten(0, 1))
        else:
            out_prob = (
                outputs["pred_logits"].flatten(0, 1).softmax(-1)
            )  # [batch_size * num_queries, num_classes]

        out_bbox = outputs["pred_boxes"].flatten(0, 1)  # [batch_size * num_queries, 4]

        # Also concat the target labels and boxes
        tgt_ids = torch.cat([v["labels"] for v in targets])
        tgt_bbox = torch.cat([v["boxes"] for v in targets])

        # Compute the classification cost. Contrary to the loss, we don't use the NLL,
        # but approximate it in 1 - proba[target class].
        # The 1 is a constant that doesn't change the matching, it can be ommitted.
        if self.class_cost_type == "face_softmax":
            cost_class = -out_prob[:, 0].unsqueeze(1).expand(-1, tgt_ids.shape[0])
        elif self.use_focal_loss:
            out_prob = out_prob[:, tgt_ids]
            neg_cost_class = (
                (1 - self.alpha) * (out_prob**self.gamma) * (-(1 - out_prob + 1e-8).log())
            )
            pos_cost_class = (
                self.alpha * ((1 - out_prob) ** self.gamma) * (-(out_prob + 1e-8).log())
            )
            cost_class = pos_cost_class - neg_cost_class
        else:
            cost_class = -out_prob[:, tgt_ids]

        # Compute the L1 cost between boxes
        cost_bbox = torch.cdist(out_bbox, tgt_bbox, p=1)

        # Compute the giou cost betwen boxes
        cost_giou = -generalized_box_iou(box_cxcywh_to_xyxy(out_bbox), box_cxcywh_to_xyxy(tgt_bbox))

        cost_gaze_heatmap = None
        if self.cost_gaze_heatmap and "pred_gaze_heatmap" in outputs and "gaze_heatmaps" in targets[0]:
            out_gaze_heatmap = outputs["pred_gaze_heatmap"].flatten(0, 1).flatten(1)
            tgt_gaze_heatmap = torch.cat([v["gaze_heatmaps"] for v in targets], dim=0).flatten(1)
            tgt_gaze_heatmap = tgt_gaze_heatmap.to(
                device=out_gaze_heatmap.device,
                dtype=out_gaze_heatmap.dtype,
            )

            if self.gaze_heatmap_cost_type == "l2":
                cost_gaze_heatmap = torch.cdist(
                    out_gaze_heatmap,
                    tgt_gaze_heatmap,
                    p=2,
                )
            else:
                pred_sq = out_gaze_heatmap.square().sum(dim=1, keepdim=True)
                tgt_sq = tgt_gaze_heatmap.square().sum(dim=1).unsqueeze(0)
                cost_gaze_heatmap = (
                    pred_sq
                    + tgt_sq
                    - 2 * out_gaze_heatmap @ tgt_gaze_heatmap.transpose(0, 1)
                ) / out_gaze_heatmap.shape[1]
                cost_gaze_heatmap = cost_gaze_heatmap.clamp_min(0)
            has_heatmap_gt = _concatenate_supervision_mask(
                targets,
                "has_gaze_gt",
                cost_gaze_heatmap.device,
            )
            if self.gaze_heatmap_cost_include_outside:
                # GazeHTA also matches out-of-frame targets against their
                # all-zero gaze heatmap.  has_outside_gt distinguishes those
                # official targets from auxiliary faces without gaze labels.
                has_heatmap_gt = has_heatmap_gt | _concatenate_supervision_mask(
                    targets,
                    "has_outside_gt",
                    cost_gaze_heatmap.device,
                )
            cost_gaze_heatmap = cost_gaze_heatmap.masked_fill(
                ~has_heatmap_gt.unsqueeze(0),
                0,
            )

        effective_cost_gaze_point = (
            self.cost_gaze_point
            if cost_gaze_point_override is None
            else cost_gaze_point_override
        )
        cost_gaze_point = None
        if effective_cost_gaze_point:
            if "pred_gaze_heatmap" not in outputs:
                raise ValueError(
                    "outputs must contain 'pred_gaze_heatmap' when "
                    "cost_gaze_point is enabled"
                )

            pred_gaze_heatmap = outputs["pred_gaze_heatmap"]
            expected_values = bs * num_queries * self.gaze_heatmap_size**2
            if pred_gaze_heatmap.numel() != expected_values:
                raise ValueError(
                    "pred_gaze_heatmap must contain one square heatmap of "
                    f"size {self.gaze_heatmap_size} per query"
                )
            flat_gaze_heatmap = pred_gaze_heatmap.reshape(
                bs * num_queries,
                self.gaze_heatmap_size**2,
            )
            peak_indices = flat_gaze_heatmap.argmax(dim=1)
            pred_gaze_points = torch.stack(
                (
                    peak_indices.remainder(self.gaze_heatmap_size),
                    torch.div(
                        peak_indices,
                        self.gaze_heatmap_size,
                        rounding_mode="floor",
                    ),
                ),
                dim=1,
            ).to(dtype=flat_gaze_heatmap.dtype)
            pred_gaze_points = pred_gaze_points / self.gaze_heatmap_size

            has_gaze_gt = _concatenate_supervision_mask(
                targets,
                "has_gaze_gt",
                pred_gaze_points.device,
            )
            tgt_gaze_points = _concatenate_mean_gaze_points(
                targets,
                device=pred_gaze_points.device,
                dtype=pred_gaze_points.dtype,
            )
            cost_gaze_point = torch.cdist(
                pred_gaze_points,
                tgt_gaze_points,
                p=2,
            )
            cost_gaze_point = cost_gaze_point.masked_fill(
                ~has_gaze_gt.unsqueeze(0),
                0,
            )

        cost_gaze_watch_outside = None
        if (
            self.cost_gaze_watch_outside
            and "pred_gaze_watch_outside" in outputs
            and "gaze_watch_outside" in targets[0]
        ):
            out_watch_outside = outputs["pred_gaze_watch_outside"].flatten(0, 1).view(-1, 1)
            tgt_watch_outside = torch.cat(
                [v["gaze_watch_outside"] for v in targets], dim=0
            ).view(1, -1)
            tgt_watch_outside = tgt_watch_outside.to(
                device=out_watch_outside.device,
                dtype=out_watch_outside.dtype,
            )
            cost_gaze_watch_outside = F.binary_cross_entropy_with_logits(
                out_watch_outside.expand(-1, tgt_watch_outside.shape[1]),
                tgt_watch_outside.expand(out_watch_outside.shape[0], -1),
                reduction="none",
            )
            has_outside_gt = _concatenate_supervision_mask(
                targets,
                "has_outside_gt",
                cost_gaze_watch_outside.device,
            )
            cost_gaze_watch_outside = cost_gaze_watch_outside.masked_fill(
                ~has_outside_gt.unsqueeze(0),
                0,
            )

        masks_present = "masks" in targets[0] and 'pred_masks' in outputs
        if masks_present:
            tgt_masks = torch.cat([v["masks"] for v in targets])
            out_masks = outputs["pred_masks"].flatten(0, 1)
            # Resize predicted masks to target mask size if needed
            # if out_masks.shape[-2:] != tgt_masks.shape[-2:]:
            #     # out_masks = F.interpolate(out_masks.unsqueeze(1), size=tgt_masks.shape[-2:], mode="bilinear", align_corners=False).squeeze(1)
            #     tgt_masks = F.interpolate(tgt_masks.unsqueeze(1).float(), size=out_masks.shape[-2:], mode="bilinear", align_corners=False).squeeze(1)

            # # Flatten masks
            # pred_masks_logits = out_masks.flatten(1)  # [P, HW]
            # tgt_masks_flat = tgt_masks.flatten(1).float()  # [T, HW]

            num_points = out_masks.shape[-2] * out_masks.shape[-1] // self.mask_point_sample_ratio

            tgt_masks = tgt_masks.to(out_masks.dtype)

            point_coords = torch.rand(1, num_points, 2, device=out_masks.device)
            pred_masks_logits = point_sample(out_masks.unsqueeze(1), point_coords.repeat(out_masks.shape[0], 1, 1), align_corners=False).squeeze(1)
            tgt_masks_flat = point_sample(tgt_masks.unsqueeze(1), point_coords.repeat(tgt_masks.shape[0], 1, 1), align_corners=False, mode="nearest").squeeze(1)

            # Binary cross-entropy with logits cost (mean over pixels), computed pairwise efficiently
            cost_mask_ce = batch_sigmoid_ce_loss(pred_masks_logits, tgt_masks_flat)

            # Dice loss cost (1 - dice coefficient)
            cost_mask_dice = batch_dice_loss(pred_masks_logits, tgt_masks_flat)

        # Final cost matrix 3 * self.cost_bbox + 2 * self.cost_class + self.cost_giou
        C = self.cost_bbox * cost_bbox + self.cost_class * cost_class + self.cost_giou * cost_giou
        if cost_gaze_heatmap is not None:
            C = C + self.cost_gaze_heatmap * cost_gaze_heatmap
        if cost_gaze_point is not None:
            C = C + effective_cost_gaze_point * cost_gaze_point
        if cost_gaze_watch_outside is not None:
            C = C + self.cost_gaze_watch_outside * cost_gaze_watch_outside
        if masks_present:
            C = C + self.cost_mask_ce * cost_mask_ce + self.cost_mask_dice * cost_mask_dice
        C = C.view(bs, num_queries, -1).cpu()

        sizes = [len(v["boxes"]) for v in targets]
        indices_pre = [linear_sum_assignment(c[i]) for i, c in enumerate(C.split(sizes, -1))]
        indices = [
            (torch.as_tensor(i, dtype=torch.int64), torch.as_tensor(j, dtype=torch.int64))
            for i, j in indices_pre
        ]

        # Compute topk indices
        if return_topk:
            return {
                "indices_o2m": self.get_top_k_matches(
                    C, sizes=sizes, k=return_topk, initial_indices=indices_pre
                )
            }

        return {"indices": indices}  # , 'indices_o2m': C.min(-1)[1]}

    def get_top_k_matches(self, C, sizes, k=1, initial_indices=None):
        indices_list = []
        # C_original = C.clone()
        for i in range(k):
            indices_k = (
                [linear_sum_assignment(c[i]) for i, c in enumerate(C.split(sizes, -1))]
                if i > 0
                else initial_indices
            )
            indices_list.append(
                [
                    (torch.as_tensor(i, dtype=torch.int64), torch.as_tensor(j, dtype=torch.int64))
                    for i, j in indices_k
                ]
            )
            for c, idx_k in zip(C.split(sizes, -1), indices_k):
                idx_k = np.stack(idx_k)
                c[:, idx_k] = 1e6
        indices_list = [
            (
                torch.cat([indices_list[i][j][0] for i in range(k)], dim=0),
                torch.cat([indices_list[i][j][1] for i in range(k)], dim=0),
            )
            for j in range(len(sizes))
        ]
        # C.copy_(C_original)
        return indices_list
