import torch
import torch.nn as nn
import torch.nn.functional as F

from ..core import register
from .hgttr.utils.box_ops import box_cxcywh_to_xyxy, box_iou


@register()
class GreedyCOCOMatcher(nn.Module):
    """COCO-style per-category greedy matching for evaluation.

    For each image, selects top-k queries by score, then per category greedily
    assigns predictions (sorted by descending score) to the best unmatched ground
    truth with IoU >= threshold.

    Returns indices in the same format as HungarianMatcher:
        [(pred_idx_tensor, gt_idx_tensor), ...]  one tuple per image
    """

    def __init__(
        self,
        num_top_queries: int = 100,
        iou_threshold: float = 0.5,
        num_classes: int = 1,
        use_focal_loss: bool = True,
        score_source: str = "det",
    ):
        super().__init__()
        if score_source not in ("det", "pair"):
            raise ValueError("score_source must be 'det' or 'pair'")
        self.num_top_queries = num_top_queries
        self.iou_threshold = iou_threshold
        self.num_classes = int(num_classes)
        self.use_focal_loss = use_focal_loss
        self.score_source = score_source

    @torch.no_grad()
    def forward(self, outputs, targets):
        logits = outputs["pred_logits"]          # [B, N, num_classes]
        pred_boxes = outputs["pred_boxes"]       # [B, N, 4] in cxcywh

        if self.use_focal_loss:
            scores = logits.sigmoid()            # [B, N, num_classes]
        else:
            scores = F.softmax(logits, dim=-1)
            scores = scores[:, :, : self.num_classes]

        pair_quality = None
        if self.score_source == "pair":
            pair_quality = outputs["pred_gaze_quality"].squeeze(-1).sigmoid()

        indices = []
        for b in range(len(targets)):
            tgt_boxes = targets[b]["boxes"]       # [G, 4] in cxcywh
            tgt_labels = targets[b]["labels"]     # [G]

            if len(tgt_boxes) == 0:
                indices.append((torch.empty(0, dtype=torch.int64, device=logits.device),
                                torch.empty(0, dtype=torch.int64, device=logits.device)))
                continue

            num_queries = scores[b].shape[0]
            k = min(self.num_top_queries, num_queries)

            if self.use_focal_loss and self.num_classes == 1:
                score_vals = scores[b].squeeze(-1)   # [N]
            else:
                score_vals = scores[b].max(dim=-1).values  # [N]
            if pair_quality is not None:
                score_vals = score_vals * pair_quality[b]

            topk_scores, topk_indices = torch.topk(score_vals, k)

            pred_boxes_xyxy = box_cxcywh_to_xyxy(pred_boxes[b][topk_indices])  # [K, 4]
            tgt_boxes_xyxy = box_cxcywh_to_xyxy(tgt_boxes)                      # [G, 4]
            ious, _ = box_iou(pred_boxes_xyxy, tgt_boxes_xyxy)                  # [K, G]

            if self.use_focal_loss and self.num_classes == 1:
                pred_labels = torch.zeros(k, dtype=torch.int64, device=logits.device)
            else:
                pred_labels = scores[b][topk_indices].argmax(dim=-1)

            matched_preds = []
            matched_gts = []
            matched_gt_set = set()

            # Sort by score descending for greedy matching
            sort_idx = torch.argsort(topk_scores, descending=True)

            for ki in sort_idx:
                ki = ki.item()
                pred_label = pred_labels[ki].item()
                best_iou = 0.0
                best_g = -1

                for gi in range(len(tgt_boxes)):
                    if gi in matched_gt_set:
                        continue
                    if tgt_labels[gi].item() != pred_label:
                        continue
                    iou_val = ious[ki, gi].item()
                    if iou_val < self.iou_threshold:
                        continue
                    if iou_val > best_iou:
                        best_iou = iou_val
                        best_g = gi

                if best_g >= 0:
                    matched_preds.append(topk_indices[ki].item())
                    matched_gts.append(best_g)
                    matched_gt_set.add(best_g)

            indices.append((
                torch.tensor(matched_preds, dtype=torch.int64, device=logits.device),
                torch.tensor(matched_gts, dtype=torch.int64, device=logits.device),
            ))

        return indices
