"""
Copied from RT-DETR (https://github.com/lyuwenyu/RT-DETR)
Copyright(c) 2023 lyuwenyu. All Rights Reserved.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

from ..core import register

__all__ = ["PostProcessor"]


def mod(a, b):
    out = a - a // b * b
    return out


@register()
class PostProcessor(nn.Module):
    __share__ = [
        "num_classes",
        "use_focal_loss",
        "num_top_queries",
        "remap_mscoco_category",
    ]

    def __init__(
        self,
        num_classes=80,
        use_focal_loss=True,
        num_top_queries=300,
        remap_mscoco_category=False,
    ) -> None:
        super().__init__()
        self.use_focal_loss = use_focal_loss
        self.num_top_queries = num_top_queries
        self.num_classes = int(num_classes)
        self.remap_mscoco_category = remap_mscoco_category
        self.deploy_mode = False

    def extra_repr(self) -> str:
        return (
            f"use_focal_loss={self.use_focal_loss}, "
            f"num_classes={self.num_classes}, "
            f"num_top_queries={self.num_top_queries}"
        )

    def forward(self, outputs, orig_target_sizes: torch.Tensor):
        logits = outputs["pred_logits"]
        boxes = outputs["pred_boxes"]
        mask_pred = outputs.get("pred_masks", None)
        masks = mask_pred

        bbox_pred = torchvision.ops.box_convert(boxes, in_fmt="cxcywh", out_fmt="xyxy")
        img_h, img_w = orig_target_sizes.unbind(1)
        scale_fct = torch.stack([img_w, img_h, img_w, img_h], dim=1)
        bbox_pred = bbox_pred * scale_fct.unsqueeze(1)

        if self.use_focal_loss:
            scores = F.sigmoid(logits)
            scores, index = torch.topk(scores.flatten(1), self.num_top_queries, dim=-1)
            labels = mod(index, self.num_classes)
            index = index // self.num_classes
            gather_index = index.unsqueeze(-1).repeat(1, 1, bbox_pred.shape[-1])
            boxes = bbox_pred.gather(dim=1, index=gather_index)
            if mask_pred is not None:
                mask_index = index.unsqueeze(-1).unsqueeze(-1).repeat(
                    1,
                    1,
                    mask_pred.shape[-2],
                    mask_pred.shape[-1],
                )
                masks = mask_pred.gather(dim=1, index=mask_index)
        else:
            scores = F.softmax(logits, dim=-1)[:, :, :-1]
            scores, labels = scores.max(dim=-1)
            boxes = bbox_pred
            if scores.shape[1] > self.num_top_queries:
                scores, index = torch.topk(scores, self.num_top_queries, dim=-1)
                labels = torch.gather(labels, dim=1, index=index)
                gather_index = index.unsqueeze(-1).repeat(1, 1, bbox_pred.shape[-1])
                boxes = torch.gather(bbox_pred, dim=1, index=gather_index)
                if mask_pred is not None:
                    mask_index = index.unsqueeze(-1).unsqueeze(-1).repeat(
                        1,
                        1,
                        mask_pred.shape[-2],
                        mask_pred.shape[-1],
                    )
                    masks = mask_pred.gather(dim=1, index=mask_index)

        if self.deploy_mode:
            if mask_pred is not None:
                return labels, boxes, scores, masks
            return labels, boxes, scores

        if self.remap_mscoco_category:
            from ..data.dataset import mscoco_label2category

            labels = torch.tensor(
                [mscoco_label2category[int(x.item())] for x in labels.flatten()]
            ).to(boxes.device).reshape(labels.shape)

        results = []
        if mask_pred is not None:
            for i, (s, l, b, m) in enumerate(zip(scores, labels, boxes, masks)):
                res = {"scores": s, "labels": l, "boxes": b}
                img_h_i, img_w_i = orig_target_sizes[i].tolist()
                m = F.interpolate(
                    m.unsqueeze(1),
                    size=(int(img_h_i), int(img_w_i)),
                    mode="bilinear",
                    align_corners=False,
                )
                res["masks"] = m > 0.0
                results.append(res)
        else:
            results = [
                {"scores": s, "labels": l, "boxes": b}
                for s, l, b in zip(scores, labels, boxes)
            ]

        return results

    def deploy(self):
        self.eval()
        self.deploy_mode = True
        return self
