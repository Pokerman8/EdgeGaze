import torch
import torch.nn as nn
import torch.nn.functional as F

from .....core import register


@register()
class GazeHeatmapLoss(nn.Module):
    def __init__(
        self,
        loss_weight: int = 1,
        gaze_heatmap_size: int = 64,
        loss_type: str = "mse",
        softmax_temperature: float = 1.0,
        coord_loss_weight: float = 0.0,
        coord_loss_type: str = "l1",
        coord_target: str = "mean",
        outside_bin: bool = False,
        eps: float = 1e-6,
    ):
        super().__init__()

        self.loss_weight = loss_weight
        self.gaze_heatmap_size = gaze_heatmap_size
        self.loss_type = loss_type.lower()
        self.softmax_temperature = softmax_temperature
        self.coord_loss_weight = coord_loss_weight
        self.coord_loss_type = coord_loss_type.lower()
        self.coord_target = coord_target.lower()
        self.outside_bin = outside_bin
        if outside_bin and self.loss_type == "mse":
            raise ValueError(
                "outside_bin requires a softmax heatmap loss "
                "(softmax_ce or softmax_kl)"
            )
        self.eps = eps
        self.loss_fn = nn.MSELoss(reduction="none")
        self.register_buffer(
            "coord_grid",
            self._build_coord_grid(gaze_heatmap_size),
            persistent=False,
        )

        supported_heatmap_losses = ("mse", "softmax_ce", "softmax_kl")
        if self.loss_type not in supported_heatmap_losses:
            raise ValueError(
                f"Unsupported gaze heatmap loss_type={loss_type}. "
                f"Expected one of {supported_heatmap_losses}."
            )
        supported_coord_losses = ("l1", "l2", "smooth_l1")
        if self.coord_loss_type not in supported_coord_losses:
            raise ValueError(
                f"Unsupported coord_loss_type={coord_loss_type}. "
                f"Expected one of {supported_coord_losses}."
            )
        supported_coord_targets = ("mean", "min", "mean_min")
        if self.coord_target not in supported_coord_targets:
            raise ValueError(
                f"Unsupported coord_target={coord_target}. "
                f"Expected one of {supported_coord_targets}."
            )

    @staticmethod
    def _build_coord_grid(size):
        coords = torch.arange(size, dtype=torch.float32) / size
        y, x = torch.meshgrid(coords, coords, indexing="ij")
        return torch.stack((x.flatten(), y.flatten()), dim=1)

    def _select_heatmap_prediction(self, outputs, idx):
        if self.loss_type == "mse":
            return outputs["pred_gaze_heatmap"][idx]

        if "pred_gaze_heatmap_logits" in outputs:
            return outputs["pred_gaze_heatmap_logits"][idx]

        pred_heatmap = outputs["pred_gaze_heatmap"][idx].clamp(
            min=self.eps,
            max=1.0 - self.eps,
        )
        return torch.logit(pred_heatmap)

    @staticmethod
    def _reduce_inside(loss, inside_mask, denominator):
        inside_mask = inside_mask.to(dtype=loss.dtype)
        loss = loss * inside_mask
        denominator = torch.as_tensor(
            denominator,
            dtype=loss.dtype,
            device=loss.device,
        ).clamp_min(1)
        return loss.sum() / denominator

    def compute_heatmap_loss(self, pred_heatmap, tgt_heatmap, tgt_watch_outside=None):
        tgt_heatmap = tgt_heatmap.flatten(1)
        pred_heatmap = pred_heatmap.flatten(1)

        if self.loss_type == "mse":
            return self.loss_fn(pred_heatmap, tgt_heatmap).mean(dim=1)

        target_mass = tgt_heatmap.sum(dim=1, keepdim=True)
        valid_target = target_mass.squeeze(1) > self.eps
        target_dist = tgt_heatmap / target_mass.clamp_min(self.eps)
        if self.outside_bin:
            if tgt_watch_outside is None:
                raise ValueError("outside_bin requires tgt_watch_outside")
            outside = (
                tgt_watch_outside.view(-1, 1).to(dtype=target_dist.dtype)
            )
            # Unified field target: in-frame rows keep the pixel Gaussian with
            # zero outside mass; outside rows are one-hot on the outside bin.
            target_dist = torch.cat(
                [target_dist * (1.0 - outside), outside],
                dim=1,
            )
            valid_target = valid_target | outside.squeeze(1).bool()
        log_prob = F.log_softmax(
            pred_heatmap / max(self.softmax_temperature, self.eps),
            dim=1,
        )

        if self.loss_type == "softmax_ce":
            loss = -(target_dist * log_prob).sum(dim=1)
        else:
            log_target = target_dist.clamp_min(self.eps).log()
            loss = (target_dist * (log_target - log_prob)).sum(dim=1)

        return loss * valid_target.to(dtype=loss.dtype)

    def _point_loss(self, pred_points, target_points):
        if self.coord_loss_type == "l1":
            return F.l1_loss(pred_points, target_points, reduction="none").sum(dim=-1)
        if self.coord_loss_type == "l2":
            return torch.sqrt(
                ((pred_points - target_points) ** 2).sum(dim=-1).clamp_min(self.eps)
            )
        return F.smooth_l1_loss(
            pred_points,
            target_points,
            reduction="none",
        ).sum(dim=-1)

    def compute_coord_loss(self, pred_heatmap_logits, tgt_points, tgt_points_padding):
        pred_heatmap_logits = pred_heatmap_logits.flatten(1)
        probs = F.softmax(
            pred_heatmap_logits / max(self.softmax_temperature, self.eps),
            dim=1,
        )
        grid = self.coord_grid.to(device=probs.device, dtype=probs.dtype)
        pred_points = probs @ grid

        valid_points = ~tgt_points_padding.to(device=probs.device)
        valid_counts = valid_points.sum(dim=1)
        target_points = tgt_points.to(device=probs.device, dtype=probs.dtype)
        target_points = target_points.clamp(0.0, 1.0)
        has_valid = valid_counts > 0

        losses = []
        if self.coord_target in ("mean", "mean_min"):
            mean_points = (
                target_points * valid_points.unsqueeze(-1).to(dtype=probs.dtype)
            ).sum(dim=1) / valid_counts.clamp_min(1).unsqueeze(-1).to(dtype=probs.dtype)
            losses.append(self._point_loss(pred_points, mean_points))

        if self.coord_target in ("min", "mean_min"):
            expanded_pred_points = pred_points.unsqueeze(1).expand_as(target_points)
            point_losses = self._point_loss(expanded_pred_points, target_points)
            point_losses = point_losses.masked_fill(~valid_points, float("inf"))
            min_loss = point_losses.min(dim=1).values
            min_loss = torch.where(has_valid, min_loss, min_loss.new_zeros(()))
            losses.append(min_loss)

        coord_loss = torch.stack(losses, dim=0).mean(dim=0)
        return coord_loss * has_valid.to(dtype=coord_loss.dtype)

    def forward(self, outputs, targets, indices, **kwargs):
        idx = kwargs["src_permutation_idx"]
        num_boxes = kwargs["num_boxes"]
        if idx[0].numel() == 0:
            zero = outputs["pred_gaze_heatmap"].sum() * 0
            if self.coord_loss_weight == 0:
                return zero
            return {
                "loss_gaze_heatmap": zero,
                "loss_gaze_coord": zero,
            }

        tgt_watch_outside = torch.cat(
            [t["gaze_watch_outside"][i] for t, (_, i) in zip(targets, indices)], dim=0
        ).view(-1)
        tgt_heatmap = torch.cat(
            [t["gaze_heatmaps"][i] for t, (_, i) in zip(targets, indices)], dim=0
        ).flatten(1, 2)
        pred_heatmap = self._select_heatmap_prediction(outputs, idx)

        inside_mask = tgt_watch_outside == 0
        if self.outside_bin:
            heatmap_loss = self.compute_heatmap_loss(
                pred_heatmap,
                tgt_heatmap,
                tgt_watch_outside=tgt_watch_outside,
            )
            # Outside rows are supervision (one-hot on the outside bin), so
            # every matched instance contributes.
            heatmap_loss = self._reduce_inside(
                heatmap_loss,
                torch.ones_like(inside_mask),
                num_boxes,
            )
        else:
            heatmap_loss = self.compute_heatmap_loss(pred_heatmap, tgt_heatmap)
            heatmap_loss = self._reduce_inside(heatmap_loss, inside_mask, num_boxes)

        if self.coord_loss_weight == 0:
            return heatmap_loss * self.loss_weight

        if "gaze_points" not in targets[0] or "gaze_points_padding" not in targets[0]:
            coord_loss = heatmap_loss * 0
        else:
            tgt_points = torch.cat(
                [t["gaze_points"][i] for t, (_, i) in zip(targets, indices)],
                dim=0,
            )
            tgt_points_padding = torch.cat(
                [
                    t["gaze_points_padding"][i]
                    for t, (_, i) in zip(targets, indices)
                ],
                dim=0,
            )
            coord_pred = (
                pred_heatmap[..., :-1] if self.outside_bin else pred_heatmap
            )
            coord_loss = self.compute_coord_loss(
                coord_pred,
                tgt_points,
                tgt_points_padding,
            )
            coord_loss = self._reduce_inside(coord_loss, inside_mask, num_boxes)

        return {
            "loss_gaze_heatmap": heatmap_loss * self.loss_weight,
            "loss_gaze_coord": coord_loss * self.coord_loss_weight,
        }
