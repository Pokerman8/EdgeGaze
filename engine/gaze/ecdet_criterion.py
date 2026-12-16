from collections import OrderedDict

import torch
import torch.nn.functional as F
from torch import nn

from ..core import register
from ..edgecrafter.criterion import ECCriterion
from ..misc.dist_utils import get_world_size, is_dist_available_and_initialized
from .hgttr.criteria.losses.GazeHeatmapLoss import GazeHeatmapLoss
from .hgttr.criteria.losses.GazeQualityLoss import GazeQualityLoss
from .hgttr.criteria.losses.GazeWatchOutsideLoss import GazeWatchOutsideLoss
from .match_utils import count_supervised_targets, filter_matched_indices


@register()
class EdgeGazeECDetCriterion(ECCriterion):
    __share__ = ["num_classes"]
    __inject__ = ["matcher"]

    def __init__(
        self,
        matcher,
        weight_dict,
        losses,
        alpha=0.2,
        gamma=2.0,
        num_classes=80,
        reg_max=32,
        boxes_weight_format=None,
        share_matched_indices=False,
        mal_alpha=None,
        use_uni_set=True,
        mask_point_sample_ratio=None,
        gaze_heatmap_size: int = 64,
        loss_gaze_heatmap_weight: float = 2,
        loss_gaze_heatmap_type: str = "mse",
        loss_gaze_heatmap_temperature: float = 1.0,
        loss_gaze_coord_weight: float = 0.0,
        loss_gaze_coord_type: str = "l1",
        loss_gaze_coord_target: str = "mean",
        loss_gaze_watch_outside_weight: float = 1,
        loss_gaze_quality_weight: float = 0.0,
        gaze_quality_l2_threshold: float = 0.15,
        gaze_quality_negative_weight: float = 0.0,
        loss_face_class_weight: float = 0.0,
        loss_gaze_dn_heatmap_weight: float = 0.0,
        loss_gaze_dn_coord_weight: float = 0.0,
        loss_gaze_dn_watch_outside_weight: float = 0.0,
        detection_loss_weight: float = 1.0,
        stage2_detection_loss_weight: float = None,
        detection_loss_switch_epoch: int = None,
        use_decoder_only_losses: bool = False,
        use_unified_gaze_field: bool = False,
        loss_saf_saliency_weight: float = 0.0,
        loss_saf_objects_weight: float = 0.0,
        loss_saf_heads_weight: float = 0.0,
        saf_dice_weight: float = 1.0,
    ):
        super().__init__(
            matcher=matcher,
            weight_dict=weight_dict,
            losses=losses,
            alpha=alpha,
            gamma=gamma,
            num_classes=num_classes,
            reg_max=reg_max,
            boxes_weight_format=boxes_weight_format,
            share_matched_indices=share_matched_indices,
            mal_alpha=mal_alpha,
            use_uni_set=use_uni_set,
            mask_point_sample_ratio=mask_point_sample_ratio,
        )
        if use_unified_gaze_field and loss_gaze_dn_coord_weight != 0:
            # compute_coord_loss multiplies the softmax by a [S*S, 2] coordinate
            # grid, which the extra outside bin does not fit.
            raise ValueError(
                "use_unified_gaze_field does not support loss_gaze_dn_coord"
            )
        if use_unified_gaze_field and loss_gaze_dn_watch_outside_weight != 0:
            # The outside log-odds are a deterministic function of the unified
            # logits, so a separate BCE would supervise the same numbers twice
            # (the main branch drops loss_gaze_watch_outside for this reason).
            raise ValueError(
                "use_unified_gaze_field does not support "
                "loss_gaze_dn_watch_outside; the outside bin is already "
                "supervised by loss_gaze_dn_heatmap"
            )
        self.use_unified_gaze_field = use_unified_gaze_field
        self.gaze_heatmap_loss = GazeHeatmapLoss(
            loss_weight=loss_gaze_heatmap_weight,
            gaze_heatmap_size=gaze_heatmap_size,
            loss_type=loss_gaze_heatmap_type,
            softmax_temperature=loss_gaze_heatmap_temperature,
            coord_loss_weight=loss_gaze_coord_weight,
            coord_loss_type=loss_gaze_coord_type,
            coord_target=loss_gaze_coord_target,
            outside_bin=use_unified_gaze_field,
        )
        gaze_losses = OrderedDict(
            [
                (
                    "loss_gaze_heatmap",
                    self.gaze_heatmap_loss,
                ),
            ]
        )
        if not use_unified_gaze_field:
            gaze_losses["loss_gaze_watch_outside"] = GazeWatchOutsideLoss(
                loss_weight=loss_gaze_watch_outside_weight
            )
        if loss_gaze_quality_weight:
            gaze_losses["loss_gaze_quality"] = GazeQualityLoss(
                loss_weight=loss_gaze_quality_weight,
                gaze_heatmap_size=gaze_heatmap_size,
                l2_threshold=gaze_quality_l2_threshold,
                negative_weight=gaze_quality_negative_weight,
            )
        self.gaze_losses = nn.ModuleDict(gaze_losses)
        self.loss_gaze_dn_heatmap_weight = loss_gaze_dn_heatmap_weight
        self.loss_gaze_dn_coord_weight = loss_gaze_dn_coord_weight
        self.loss_gaze_dn_watch_outside_weight = loss_gaze_dn_watch_outside_weight
        self.loss_face_class_weight = loss_face_class_weight
        self.detection_loss_weight = detection_loss_weight
        self.stage2_detection_loss_weight = stage2_detection_loss_weight
        self.detection_loss_switch_epoch = detection_loss_switch_epoch
        self.use_decoder_only_losses = use_decoder_only_losses
        # Scene-Attention-Field losses: image-level, no matching. Channel order
        # follows engine.gaze.dataset.PRIOR_CHANNELS = (saliency, objects, heads).
        self.saf_loss_weights = (
            loss_saf_saliency_weight,
            loss_saf_objects_weight,
            loss_saf_heads_weight,
        )
        self.saf_dice_weight = saf_dice_weight

    def _compute_saf_loss_group(self, outputs, targets):
        if "pred_saf_logits" not in outputs or not any(self.saf_loss_weights):
            return {}
        if any("prior_maps" not in target for target in targets):
            return {}
        pred = outputs["pred_saf_logits"]
        target_maps = torch.stack([t["prior_maps"] for t in targets]).to(pred.dtype)
        valid = torch.stack([t["prior_maps_valid"] for t in targets])
        if pred.shape[-2:] != target_maps.shape[-2:]:
            raise ValueError(
                f"SAF field {tuple(pred.shape[-2:])} does not match prior maps "
                f"{tuple(target_maps.shape[-2:])}"
            )

        losses = {}
        names = ("loss_saf_saliency", "loss_saf_objects", "loss_saf_heads")
        for channel, (name, weight) in enumerate(zip(names, self.saf_loss_weights)):
            if weight == 0:
                continue
            channel_valid = valid[:, channel]
            if not channel_valid.any():
                # Keep the key so logging stays aligned across steps.
                losses[name] = pred.sum() * 0
                continue
            logits = pred[channel_valid, channel].flatten(1)
            target = target_maps[channel_valid, channel].flatten(1)
            if channel == 0:
                # saliency channel: match the prior *distribution*
                target = target / target.sum(dim=1, keepdim=True).clamp_min(1e-12)
                log_prob = F.log_softmax(logits, dim=1)
                log_target = torch.log(target.clamp_min(1e-12))
                loss = (target * (log_target - log_prob)).sum(dim=1).mean()
            else:
                # occupancy channels: per-cell BCE + Dice (heads cover few cells)
                loss = F.binary_cross_entropy_with_logits(logits, target)
                if self.saf_dice_weight:
                    prob = logits.sigmoid()
                    intersection = (prob * target).sum(dim=1)
                    dice = 1 - (2 * intersection + 1) / (prob.sum(dim=1) + target.sum(dim=1) + 1)
                    loss = loss + self.saf_dice_weight * dice.mean()
            losses[name] = loss * weight
        return losses

    def _get_detection_loss_weight(self, epoch=None):
        if (
            epoch is not None
            and self.stage2_detection_loss_weight is not None
            and self.detection_loss_switch_epoch is not None
            and epoch >= self.detection_loss_switch_epoch
        ):
            return self.stage2_detection_loss_weight
        return self.detection_loss_weight

    def _scale_detection_losses(self, losses, epoch=None):
        weight = self._get_detection_loss_weight(epoch)
        if weight == 1:
            return losses
        return {k: v * weight for k, v in losses.items()}

    def forward(self, outputs, targets, **kwargs):
        non_gaze_output_keys = (
            "aux_outputs",
            "enc_aux_outputs",
            "pre_outputs",
            "dn_outputs",
            "dn_pre_outputs",
            "dn_meta",
            "dn_gaze_outputs",
        )
        outputs_without_aux = {
            k: v
            for k, v in outputs.items()
            if k not in non_gaze_output_keys
        }

        if self.use_decoder_only_losses:
            losses = self._compute_ecdet_main_loss_group(
                outputs_without_aux,
                targets,
            )
            losses = self._scale_detection_losses(losses, kwargs.get("epoch"))
            losses.update(self._compute_gaze_loss_group(outputs_without_aux, targets))
            losses.update(self._compute_saf_loss_group(outputs_without_aux, targets))

            for i, aux_outputs in enumerate(outputs.get("aux_outputs", [])):
                aux_detection_losses = self._compute_ecdet_main_loss_group(
                    aux_outputs,
                    targets,
                    suffix=f"_aux_{i}",
                )
                losses.update(
                    self._scale_detection_losses(
                        aux_detection_losses,
                        kwargs.get("epoch"),
                    )
                )
                losses.update(
                    self._compute_gaze_loss_group(
                        aux_outputs,
                        targets,
                        suffix=f"_{i}",
                    )
                )

            return losses

        if "aux_outputs" in outputs:
            losses = super().forward(outputs, targets, **kwargs)
            losses = self._scale_detection_losses(losses, kwargs.get("epoch"))
            losses.update(self._compute_gaze_loss_group(outputs_without_aux, targets))
            losses.update(self._compute_saf_loss_group(outputs_without_aux, targets))
            losses.update(
                self._compute_gaze_dn_loss_group(
                    outputs.get("dn_gaze_outputs"),
                    targets,
                )
            )

            for i, aux_outputs in enumerate(outputs["aux_outputs"]):
                losses.update(
                    self._compute_gaze_loss_group(
                        aux_outputs,
                        targets,
                        suffix=f"_{i}",
                    )
                )

            return losses

        losses = self._compute_ecdet_main_loss_group(outputs_without_aux, targets)
        losses = self._scale_detection_losses(losses, kwargs.get("epoch"))
        losses.update(self._compute_gaze_loss_group(outputs_without_aux, targets))
        losses.update(self._compute_saf_loss_group(outputs_without_aux, targets))
        losses.update(
            self._compute_gaze_dn_loss_group(
                outputs.get("dn_gaze_outputs"),
                targets,
            )
        )
        return losses

    def _compute_ecdet_main_loss_group(self, outputs, targets, suffix=""):
        indices = self.matcher(outputs, targets)["indices"]
        self._clear_cache()

        num_boxes = sum(len(t["labels"]) for t in targets)
        num_boxes = torch.as_tensor(
            [num_boxes],
            dtype=torch.float,
            device=outputs["pred_logits"].device,
        )
        if is_dist_available_and_initialized():
            torch.distributed.all_reduce(num_boxes)
        num_boxes = torch.clamp(num_boxes / get_world_size(), min=1).item()

        losses = {}
        for loss in self.losses:
            if loss == "local" and (
                "pred_corners" not in outputs or "ref_points" not in outputs
            ):
                continue
            meta = self.get_loss_meta_info(loss, outputs, targets, indices)
            loss_dict = self.get_loss(loss, outputs, targets, indices, num_boxes, **meta)
            loss_dict = {
                k: loss_dict[k] * self.weight_dict[k]
                for k in loss_dict
                if k in self.weight_dict
            }
            losses.update(
                {f"{key}{suffix}": value for key, value in loss_dict.items()}
            )

        return losses

    def _compute_gaze_loss_group(self, outputs, targets, suffix=""):
        if (
            "pred_gaze_heatmap" not in outputs
            or "pred_gaze_watch_outside" not in outputs
        ):
            return {}

        all_indices = self.matcher(outputs, targets)["indices"]

        losses = {}
        if self.loss_face_class_weight:
            face_logits = outputs["pred_face_logits"]
            face_targets = torch.ones(
                face_logits.shape[:2],
                dtype=torch.long,
                device=face_logits.device,
            )
            face_targets[self._get_src_permutation_idx(all_indices)] = 0
            losses[f"loss_face_class{suffix}"] = (
                F.cross_entropy(face_logits.transpose(1, 2), face_targets)
                * self.loss_face_class_weight
            )

        for loss_name, loss_fn in self.gaze_losses.items():
            if isinstance(loss_fn, GazeWatchOutsideLoss):
                mask_key = "has_outside_gt"
            elif isinstance(loss_fn, GazeQualityLoss):
                mask_key = "has_gaze_gt"
            elif self.use_unified_gaze_field:
                # The unified field supervises every annotated instance:
                # in-frame ones target the pixel bins, watch-outside ones
                # target the outside bin.
                mask_key = ("has_gaze_gt", "has_outside_gt")
            else:
                mask_key = "has_gaze_gt"
            indices = filter_matched_indices(all_indices, targets, mask_key)
            src_permutation_idx = self._get_src_permutation_idx(indices)
            num_boxes = count_supervised_targets(
                targets,
                mask_key,
                outputs["pred_logits"].device,
            )
            if is_dist_available_and_initialized():
                torch.distributed.all_reduce(num_boxes)
            num_boxes = torch.clamp(num_boxes / get_world_size(), min=1).item()
            loss = loss_fn(
                outputs,
                targets,
                indices,
                src_permutation_idx=src_permutation_idx,
                num_boxes=num_boxes,
            )
            if loss is not None:
                if isinstance(loss, dict):
                    losses.update({f"{k}{suffix}": v for k, v in loss.items()})
                else:
                    losses[f"{loss_name}{suffix}"] = loss

        return losses

    def _compute_gaze_dn_loss_group(self, dn_outputs, targets):
        if dn_outputs is None:
            return {}
        if (
            self.loss_gaze_dn_heatmap_weight == 0
            and self.loss_gaze_dn_coord_weight == 0
            and self.loss_gaze_dn_watch_outside_weight == 0
        ):
            return {}

        pred_heatmap = dn_outputs["pred_gaze_heatmap"]
        pred_heatmap_for_loss = dn_outputs.get("pred_gaze_heatmap_logits", pred_heatmap)
        pred_watch_outside = dn_outputs["pred_gaze_watch_outside"]
        target_indices = dn_outputs["target_indices"]
        valid_mask = dn_outputs["valid_mask"].bool()

        heatmap_terms = []
        coord_terms = []
        watch_logits = []
        watch_targets = []

        for batch_idx, target in enumerate(targets):
            mask = valid_mask[batch_idx] & (target_indices[batch_idx] >= 0)
            if not mask.any():
                continue

            tgt_idx = target_indices[batch_idx][mask]
            tgt_watch_outside = target["gaze_watch_outside"][tgt_idx].view(-1).to(
                device=pred_watch_outside.device
            )
            has_gaze_gt = target["has_gaze_gt"][tgt_idx].to(
                device=pred_watch_outside.device,
                dtype=torch.bool,
            )
            has_outside_gt = target["has_outside_gt"][tgt_idx].to(
                device=pred_watch_outside.device,
                dtype=torch.bool,
            )
            batch_watch_logits = pred_watch_outside[batch_idx][mask].view(-1)

            if self.loss_gaze_dn_watch_outside_weight != 0 and has_outside_gt.any():
                watch_logits.append(batch_watch_logits[has_outside_gt])
                watch_targets.append(
                    tgt_watch_outside[has_outside_gt].to(pred_watch_outside.dtype)
                )

            if (
                self.loss_gaze_dn_heatmap_weight == 0
                and self.loss_gaze_dn_coord_weight == 0
            ):
                continue

            if self.use_unified_gaze_field:
                # The unified field supervises every annotated instance: in-frame
                # rows target the pixel bins, watch-outside rows the outside bin.
                supervised_mask = has_gaze_gt | has_outside_gt
            else:
                supervised_mask = has_gaze_gt & (tgt_watch_outside == 0)
            if not supervised_mask.any():
                continue

            pred = pred_heatmap_for_loss[batch_idx][mask][supervised_mask]
            tgt = target["gaze_heatmaps"][tgt_idx[supervised_mask]].to(
                device=pred.device,
                dtype=pred.dtype,
            )
            if self.loss_gaze_dn_heatmap_weight != 0:
                heatmap_terms.append(
                    self.gaze_heatmap_loss.compute_heatmap_loss(
                        pred,
                        tgt,
                        tgt_watch_outside[supervised_mask]
                        if self.use_unified_gaze_field
                        else None,
                    )
                )
            if self.loss_gaze_dn_coord_weight != 0:
                # Unreachable under the unified field (rejected in __init__), so
                # supervised_mask is the plain in-frame mask here.
                tgt_points = target["gaze_points"][tgt_idx[supervised_mask]].to(
                    device=pred.device,
                    dtype=pred.dtype,
                )
                tgt_points_padding = target["gaze_points_padding"][
                    tgt_idx[supervised_mask]
                ].to(device=pred.device)
                coord_terms.append(
                    self.gaze_heatmap_loss.compute_coord_loss(
                        pred,
                        tgt_points,
                        tgt_points_padding,
                    )
                )

        zero = pred_heatmap.sum() * 0 + pred_watch_outside.sum() * 0

        def distributed_mean(terms):
            local_count = sum(term.numel() for term in terms)
            count = zero.new_tensor(float(local_count))
            if is_dist_available_and_initialized():
                torch.distributed.all_reduce(count)
            denominator = (count / get_world_size()).clamp_min(1)
            local_sum = torch.cat(terms).sum() if terms else zero
            return local_sum / denominator

        losses = {}
        if self.loss_gaze_dn_heatmap_weight != 0:
            losses["loss_gaze_dn_heatmap"] = (
                distributed_mean(heatmap_terms) * self.loss_gaze_dn_heatmap_weight
            )

        if self.loss_gaze_dn_coord_weight != 0:
            losses["loss_gaze_dn_coord"] = (
                distributed_mean(coord_terms) * self.loss_gaze_dn_coord_weight
            )

        if self.loss_gaze_dn_watch_outside_weight != 0:
            watch_terms = []
            if watch_logits:
                watch_terms.append(
                    F.binary_cross_entropy_with_logits(
                        torch.cat(watch_logits),
                        torch.cat(watch_targets),
                        reduction="none",
                    )
                )
            losses["loss_gaze_dn_watch_outside"] = (
                distributed_mean(watch_terms)
                * self.loss_gaze_dn_watch_outside_weight
            )

        return losses
