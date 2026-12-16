"""Cross-check reconstructed diagnostic statistics against current Torch matcher.

This tests the working implementation, not the historical submission runtime.
Random continuous fixtures intentionally avoid ambiguous assignment ties.
"""
import unittest

import numpy as np
import torch

from engine.edgecrafter.matcher import HungarianMatcher
from evaluation.detection import Protocol, box_iou, evaluate_records


class HungarianParityTests(unittest.TestCase):
    def test_four_cost_diagnostics_against_current_torch_matcher(self):
        torch.set_num_threads(1)
        for seed in range(8):
            rng = np.random.default_rng(seed)
            gt_boxes = np.array([[0.05, 0.1, 0.25, 0.3], [0.4, 0.4, 0.6, 0.6],
                                 [0.7, 0.6, 0.9, 0.8]], dtype=np.float32)
            pred_boxes = np.concatenate([gt_boxes + rng.normal(0, 0.015, (3, 4)),
                                         [[0.1, 0.65, 0.3, 0.85], [0.65, 0.1, 0.85, 0.3]]]).astype(np.float32)
            logits = torch.tensor(rng.normal(0, 2, (1, 5, 1)), dtype=torch.float32)
            outside_logits = torch.tensor(rng.normal(0, 2, (1, 5, 1)), dtype=torch.float32)
            heatmaps = rng.random((5, 8, 8), dtype=np.float32)
            points = np.array([[[0.2, 0.3], [0.4, 0.5]], [[-1, -1], [-1, -1]],
                               [[0.8, 0.2], [0.8, 0.2]]], dtype=np.float32)
            boxes_cxcywh = lambda boxes: np.concatenate([(boxes[:, :2] + boxes[:, 2:]) / 2,
                                                         boxes[:, 2:] - boxes[:, :2]], axis=-1)
            outputs = {"pred_logits": logits, "pred_boxes": torch.tensor(boxes_cxcywh(pred_boxes))[None],
                       "pred_gaze_heatmap": torch.tensor(heatmaps)[None],
                       "pred_gaze_watch_outside": outside_logits}
            targets = [{"boxes": torch.tensor(boxes_cxcywh(gt_boxes)), "labels": torch.zeros(3, dtype=torch.long),
                        "gaze_points": torch.tensor(points),
                        "gaze_points_padding": torch.tensor([[False, False], [True, True], [False, False]]),
                        "has_gaze_gt": torch.tensor([True, False, True]),
                        "has_outside_gt": torch.tensor([True, True, True]),
                        "gaze_watch_outside": torch.tensor([False, True, False])}]
            record = {"image_id": str(seed), "image_size": [64, 64], "predictions": [], "targets": []}
            for q in range(5):
                record["predictions"].append({"bbox_xyxy": pred_boxes[q].tolist(),
                    "score": float(logits.sigmoid()[0, q, 0]), "gaze_heatmap": heatmaps[q],
                    "inout_score": float(1 - outside_logits.sigmoid()[0, q, 0]),
                    "outside_logit": float(outside_logits[0, q, 0])})
            for g in range(3):
                record["targets"].append({"bbox_xyxy": gt_boxes[g].tolist(), "inside": g != 1,
                    "gaze_valid": g != 1, "outside_valid": True,
                    "gaze_points": points[g].tolist() if g != 1 else []})
            result = evaluate_records([record], Protocol(auc_protocols=()))
            ious = box_iou(pred_boxes, gt_boxes)
            for gaze, out in ((100, 5), (0, 5), (100, 0), (0, 0)):
                matcher = HungarianMatcher(weight_dict={"cost_class": 2, "cost_bbox": 5, "cost_giou": 2,
                    "cost_gaze_point": gaze, "cost_gaze_watch_outside": out},
                    use_focal_loss=True, gaze_heatmap_size=8)
                pi, gi = matcher(outputs, targets)["indices"][0]
                distances, hits = [], []
                for p, g in zip(pi.tolist(), gi.tolist()):
                    if g != 1:
                        row, col = np.unravel_index(heatmaps[p].argmax(), (8, 8))
                        distance = np.linalg.norm(np.array([col / 8, row / 8]) - points[g].mean(axis=0))
                        distances.append(distance)
                        hits.append(ious[p, g] > 0.5 and distance < 0.15)
                    else:
                        hits.append(ious[p, g] > 0.5)
                actual = result["hungarian_diagnostics"][f"gaze{gaze}_out{out}"]
                with self.subTest(seed=seed, gaze=gaze, out=out):
                    self.assertEqual(actual["assigned"], len(pi))
                    self.assertAlmostEqual(actual["historical_matched_pair_hit"], np.mean(hits))
                    self.assertAlmostEqual(actual["conditional_assigned"]["distance_to_mean_gt"],
                                           np.mean(distances), places=6)


if __name__ == "__main__":
    unittest.main()
