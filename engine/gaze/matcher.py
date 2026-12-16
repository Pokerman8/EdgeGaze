import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from torch import nn

from ..core import register
from ..edgecrafter.box_ops import box_cxcywh_to_xyxy, generalized_box_iou
from ..edgecrafter.matcher import _concatenate_mean_gaze_points


def _concatenate_supervision_mask(targets, key, device):
    masks = []
    for target in targets:
        if key not in target or target[key].ndim != 1:
            raise ValueError(f"each target must contain a one-dimensional {key!r} mask")
        if len(target[key]) != len(target["boxes"]):
            raise ValueError(f"target[{key!r}] must align with target['boxes']")
        masks.append(target[key].bool())
    return torch.cat(masks).to(device=device)


@register()
class GazeMatcher(nn.Module):
    def __init__(
        self,
        loss_bbox_coeff: float = 1,
        loss_giou_coeff: float = 1,
        cost_class_coeff: float = 1,
        cost_bbox_coeff: float = 1,
        cost_gaze_watch_outside_coeff: float = 0,
        cost_gaze_heatmap_coeff: float = 0,
    ):
        super().__init__()

        self.cost_class_coeff = cost_class_coeff
        self.cost_bbox_coeff = cost_bbox_coeff
        self.loss_bbox_coeff = loss_bbox_coeff
        self.loss_giou_coeff = loss_giou_coeff
        self.cost_gaze_watch_outside_coeff = cost_gaze_watch_outside_coeff
        self.cost_gaze_heatmap_coeff = cost_gaze_heatmap_coeff

        assert (
            cost_class_coeff != 0
            or cost_bbox_coeff != 0
            or cost_gaze_watch_outside_coeff != 0
            or cost_gaze_heatmap_coeff != 0
        ), "all costs cant be 0"

    def set_epoch(self, epoch):
        return None

    @torch.no_grad()
    def forward(self, outputs, targets):
        bs, num_queries = outputs["pred_logits"].shape[:2]
        sizes = [len(v["boxes"]) for v in targets]
        total_targets = sum(sizes)
        if total_targets == 0:
            return [
                (
                    torch.empty((0,), dtype=torch.int64),
                    torch.empty((0,), dtype=torch.int64),
                )
                for _ in range(bs)
            ]

        out_prob = outputs["pred_logits"].flatten(0, 1).sigmoid()
        out_bbox = outputs["pred_boxes"].flatten(0, 1)
        tgt_bbox = torch.cat([v["boxes"] for v in targets])

        cost_class = -out_prob.repeat(1, total_targets)
        cost_bbox = self.loss_bbox_coeff * torch.cdist(out_bbox, tgt_bbox, p=1)
        cost_giou = self.loss_giou_coeff * -generalized_box_iou(
            box_cxcywh_to_xyxy(out_bbox),
            box_cxcywh_to_xyxy(tgt_bbox),
        )

        cost_matrix = (
            self.cost_bbox_coeff * (cost_giou + cost_bbox)
            + self.cost_class_coeff * cost_class
        )

        if (
            self.cost_gaze_heatmap_coeff
            and "pred_gaze_heatmap" in outputs
            and "gaze_heatmaps" in targets[0]
        ):
            out_gaze_heatmap = outputs["pred_gaze_heatmap"].flatten(0, 1).flatten(1)
            tgt_gaze_heatmap = torch.cat(
                [v["gaze_heatmaps"] for v in targets], dim=0
            ).flatten(1)
            tgt_gaze_heatmap = tgt_gaze_heatmap.to(
                device=out_gaze_heatmap.device, dtype=out_gaze_heatmap.dtype
            )
            pred_sq = out_gaze_heatmap.square().sum(dim=1, keepdim=True)
            tgt_sq = tgt_gaze_heatmap.square().sum(dim=1).unsqueeze(0)
            cost_gaze_heatmap = (
                pred_sq + tgt_sq - 2 * out_gaze_heatmap @ tgt_gaze_heatmap.transpose(0, 1)
            ) / out_gaze_heatmap.shape[1]
            cost_gaze_heatmap = cost_gaze_heatmap.clamp_min(0)
            has_gaze_gt = _concatenate_supervision_mask(
                targets,
                "has_gaze_gt",
                cost_gaze_heatmap.device,
            )
            cost_gaze_heatmap = cost_gaze_heatmap.masked_fill(
                ~has_gaze_gt.unsqueeze(0),
                0,
            )
            cost_matrix = cost_matrix + self.cost_gaze_heatmap_coeff * cost_gaze_heatmap

        if (
            self.cost_gaze_watch_outside_coeff
            and "pred_gaze_watch_outside" in outputs
            and "gaze_watch_outside" in targets[0]
        ):
            out_watch_outside = (
                outputs["pred_gaze_watch_outside"].flatten(0, 1).view(-1, 1)
            )
            tgt_watch_outside = torch.cat(
                [v["gaze_watch_outside"] for v in targets], dim=0
            ).view(1, -1)
            tgt_watch_outside = tgt_watch_outside.to(
                device=out_watch_outside.device, dtype=out_watch_outside.dtype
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
            cost_matrix = (
                cost_matrix + self.cost_gaze_watch_outside_coeff * cost_gaze_watch_outside
            )

        cost_matrix = cost_matrix.view(bs, num_queries, -1).cpu()

        indices = [
            linear_sum_assignment(c[i])
            for i, c in enumerate(cost_matrix.split(sizes, -1))
        ]
        return [
            (
                torch.as_tensor(i, dtype=torch.int64),
                torch.as_tensor(j, dtype=torch.int64),
            )
            for i, j in indices
        ]


@register()
class GazeHTACompatibleMatcher(nn.Module):
    """Adapt GazeHTA's evaluation assignment to EdgeGaze outputs."""

    def __init__(
        self,
        gaze_heatmap_size: int = 64,
        cost_head_center: float = 1.0,
        cost_gaze: float = 2.5,
        cost_gaze_watch_outside: float = 1.0,
        cost_score: float = 0.5,
        gaze_heatmap_scale: float = 0.1,
        inside_gaze_point_scale: float = 0.5,
        inside_watch_outside_scale: float = 0.5,
        **kwargs,
    ):
        super().__init__()
        self.gaze_heatmap_size = gaze_heatmap_size
        self.cost_head_center = cost_head_center
        self.cost_gaze = cost_gaze
        self.cost_gaze_watch_outside = cost_gaze_watch_outside
        self.cost_score = cost_score
        self.gaze_heatmap_scale = gaze_heatmap_scale
        self.inside_gaze_point_scale = inside_gaze_point_scale
        self.inside_watch_outside_scale = inside_watch_outside_scale

    def set_epoch(self, epoch):
        return None

    @torch.no_grad()
    def forward(self, outputs, targets):
        bs, num_queries = outputs["pred_logits"].shape[:2]
        sizes = [len(target["boxes"]) for target in targets]
        if sum(sizes) == 0:
            empty = torch.empty((0,), dtype=torch.int64)
            return {"indices": [(empty.clone(), empty.clone()) for _ in targets]}

        pred_boxes = outputs["pred_boxes"].flatten(0, 1)
        target_boxes = torch.cat([target["boxes"] for target in targets])
        cost_head_center = torch.cdist(
            pred_boxes[:, :2],
            target_boxes[:, :2].to(pred_boxes),
            p=2,
        )

        pred_heatmaps = outputs["pred_gaze_heatmap"].reshape(
            bs * num_queries,
            self.gaze_heatmap_size**2,
        )
        target_heatmaps = torch.cat(
            [target["gaze_heatmaps"] for target in targets]
        ).reshape(-1, self.gaze_heatmap_size**2).to(pred_heatmaps)
        cost_gaze_heatmap = torch.cdist(pred_heatmaps, target_heatmaps, p=2)

        peak_indices = pred_heatmaps.argmax(dim=1)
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
        ).to(dtype=pred_heatmaps.dtype) / self.gaze_heatmap_size
        target_gaze_points = _concatenate_mean_gaze_points(
            targets,
            device=pred_gaze_points.device,
            dtype=pred_gaze_points.dtype,
        )
        has_gaze_gt = _concatenate_supervision_mask(
            targets,
            "has_gaze_gt",
            pred_gaze_points.device,
        )
        cost_gaze_point = torch.cdist(
            pred_gaze_points,
            target_gaze_points,
            p=2,
        )
        cost_gaze_point[:, has_gaze_gt] *= self.inside_gaze_point_scale
        cost_gaze_point[:, ~has_gaze_gt] = 0
        cost_gaze = (
            cost_gaze_point + self.gaze_heatmap_scale * cost_gaze_heatmap
        ) / 2

        target_outside = torch.cat(
            [target["gaze_watch_outside"] for target in targets]
        ).reshape(-1, 1).to(pred_heatmaps)
        pred_outside = outputs["pred_gaze_watch_outside"].flatten(0, 1).reshape(-1, 1)
        # GazeHTA emits probabilities; EdgeGaze emits BCE logits.
        pred_outside = pred_outside.sigmoid()
        cost_watch_outside = torch.cdist(pred_outside, target_outside, p=1)
        cost_watch_outside[:, ~target_outside.squeeze(1).bool()] *= (
            self.inside_watch_outside_scale
        )

        pred_score = outputs["pred_logits"].sigmoid().amax(dim=-1).flatten()
        cost_score = (pred_score[:, None] - 1.0).abs()

        cost_matrix = (
            self.cost_head_center * cost_head_center
            + self.cost_gaze * cost_gaze
            + self.cost_gaze_watch_outside * cost_watch_outside
            + self.cost_score * cost_score
        )
        cost_matrix = torch.nan_to_num(
            cost_matrix,
            nan=0.0,
            posinf=1e6,
            neginf=-1e6,
        ).view(bs, num_queries, -1).cpu()
        assignments = [
            linear_sum_assignment(cost[index])
            for index, cost in enumerate(cost_matrix.split(sizes, dim=-1))
        ]
        return {
            "indices": [
                (
                    torch.as_tensor(source, dtype=torch.int64),
                    torch.as_tensor(target, dtype=torch.int64),
                )
                for source, target in assignments
            ]
        }
