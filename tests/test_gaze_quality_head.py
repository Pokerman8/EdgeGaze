import unittest

import torch
import torch.nn as nn

from engine.gaze.greedy_matcher import GreedyCOCOMatcher
from engine.gaze.hgttr.criteria.evals.GazeMAP import GazeMAP
from engine.gaze.hgttr.criteria.losses.GazeQualityLoss import GazeQualityLoss

SIZE = 4


def _heatmap(x, y, size=SIZE):
    heatmap = torch.zeros(size, size)
    heatmap[y, x] = 1.0
    return heatmap.flatten()


def _logit(p):
    return torch.log(torch.tensor(p) / (1.0 - torch.tensor(p)))


def _target(boxes, gaze_points, watch_outside=None):
    num_targets = len(boxes)
    if watch_outside is None:
        watch_outside = [0] * num_targets
    return {
        "boxes": torch.tensor(boxes, dtype=torch.float32),
        "labels": torch.zeros(num_targets, dtype=torch.int64),
        "gaze_points": torch.tensor(gaze_points, dtype=torch.float32).view(
            num_targets, 1, 2
        ),
        "gaze_points_padding": torch.zeros(num_targets, 1, dtype=torch.bool),
        "gaze_watch_outside": torch.tensor(watch_outside).view(num_targets, 1),
        "has_gaze_gt": torch.ones(num_targets, dtype=torch.bool),
        "has_outside_gt": torch.zeros(num_targets, dtype=torch.bool),
        "img_size": torch.tensor([[float(SIZE), float(SIZE)]]).repeat(
            num_targets, 1
        ),
    }


class GazeQualityLossTest(unittest.TestCase):
    def _loss(self, **kwargs):
        return GazeQualityLoss(
            loss_weight=1.0, gaze_heatmap_size=SIZE, l2_threshold=0.15, **kwargs
        )

    def test_binary_targets_follow_threshold(self):
        # query0 peak (1,1)/4=(0.25,0.25) == GT -> label 1
        # query1 peak (3,3)/4=(0.75,0.75), GT (0.25,0.25) -> d>0.15 -> label 0
        outputs = {
            "pred_gaze_heatmap": torch.stack(
                [_heatmap(1, 1), _heatmap(3, 3)]
            ).unsqueeze(0),
            "pred_gaze_quality": torch.tensor([[[10.0], [-10.0]]]),
        }
        targets = [_target([[0.3, 0.3, 0.2, 0.2]] * 2, [[0.25, 0.25]] * 2)]
        indices = [(torch.tensor([0, 1]), torch.tensor([0, 1]))]
        idx = (torch.tensor([0, 0]), torch.tensor([0, 1]))

        correct = self._loss()(
            outputs, targets, indices, src_permutation_idx=idx, num_boxes=2
        )
        outputs_flipped = dict(
            outputs, pred_gaze_quality=torch.tensor([[[-10.0], [10.0]]])
        )
        flipped = self._loss()(
            outputs_flipped, targets, indices, src_permutation_idx=idx, num_boxes=2
        )
        self.assertLess(correct.item(), 1e-3)
        self.assertGreater(flipped.item(), 5.0)

    def test_watch_outside_targets_are_excluded(self):
        outputs = {
            "pred_gaze_heatmap": torch.stack(
                [_heatmap(1, 1), _heatmap(3, 3)]
            ).unsqueeze(0),
            "pred_gaze_quality": torch.tensor([[[10.0], [123.0]]]),
        }
        targets = [
            _target(
                [[0.3, 0.3, 0.2, 0.2]] * 2,
                [[0.25, 0.25]] * 2,
                watch_outside=[0, 1],
            )
        ]
        indices = [(torch.tensor([0, 1]), torch.tensor([0, 1]))]
        idx = (torch.tensor([0, 0]), torch.tensor([0, 1]))

        loss = self._loss()(
            outputs, targets, indices, src_permutation_idx=idx, num_boxes=2
        )
        outputs_changed = dict(
            outputs, pred_gaze_quality=torch.tensor([[[10.0], [-123.0]]])
        )
        loss_changed = self._loss()(
            outputs_changed, targets, indices, src_permutation_idx=idx, num_boxes=2
        )
        self.assertAlmostEqual(loss.item(), loss_changed.item(), places=6)

    def test_gradient_reaches_trunk_but_not_heatmap_head(self):
        query = torch.randn(1, 2, 8, requires_grad=True)
        quality_head = nn.Linear(8, 1)
        heatmap_head = nn.Linear(8, SIZE * SIZE)

        outputs = {
            "pred_gaze_heatmap": heatmap_head(query).sigmoid(),
            "pred_gaze_quality": quality_head(query),
        }
        targets = [_target([[0.3, 0.3, 0.2, 0.2]] * 2, [[0.25, 0.25]] * 2)]
        indices = [(torch.tensor([0, 1]), torch.tensor([0, 1]))]
        idx = (torch.tensor([0, 0]), torch.tensor([0, 1]))

        loss = self._loss()(
            outputs, targets, indices, src_permutation_idx=idx, num_boxes=2
        )
        loss.backward()

        self.assertIsNotNone(query.grad)
        self.assertGreater(query.grad.abs().sum().item(), 0.0)
        self.assertIsNotNone(quality_head.weight.grad)
        self.assertIsNone(heatmap_head.weight.grad)

    def test_missing_quality_output_raises(self):
        outputs = {"pred_gaze_heatmap": _heatmap(1, 1).view(1, 1, -1)}
        targets = [_target([[0.3, 0.3, 0.2, 0.2]], [[0.25, 0.25]])]
        indices = [(torch.tensor([0]), torch.tensor([0]))]
        idx = (torch.tensor([0]), torch.tensor([0]))
        with self.assertRaises(KeyError):
            self._loss()(
                outputs, targets, indices, src_permutation_idx=idx, num_boxes=1
            )


class PairScoreRankingTest(unittest.TestCase):
    def _outputs(self):
        # query A: high det score, bad gaze; query B: lower det score, good gaze.
        return {
            "pred_logits": torch.tensor([[[_logit(0.9)], [_logit(0.6)]]]),
            "pred_boxes": torch.tensor(
                [[[0.3, 0.3, 0.2, 0.2], [0.3, 0.3, 0.2, 0.2]]]
            ),
            "pred_gaze_heatmap": torch.stack(
                [_heatmap(3, 3), _heatmap(1, 1)]
            ).unsqueeze(0),
            "pred_gaze_quality": torch.tensor([[[_logit(0.1)], [_logit(0.9)]]]),
        }

    def _targets(self):
        return [_target([[0.3, 0.3, 0.2, 0.2]], [[0.25, 0.25]])]

    def test_gaze_map_pair_beats_det_ranking(self):
        outputs, targets = self._outputs(), self._targets()

        det_map = GazeMAP(gaze_heatmap_size=SIZE, face_score_threshold=0.0)
        det_map(outputs, targets)
        pair_map = GazeMAP(
            gaze_heatmap_size=SIZE,
            face_score_threshold=0.0,
            score_source="pair",
            metric_name="gaze_map_pair",
        )
        pair_map(outputs, targets)

        det_ap = det_map.get_metrics()["gaze_map"]
        pair_ap = pair_map.get_metrics()["gaze_map_pair"]
        self.assertGreater(pair_ap, det_ap)
        self.assertAlmostEqual(pair_ap, 1.0, places=6)

    def test_greedy_pair_score_changes_selection(self):
        outputs, targets = self._outputs(), self._targets()

        det_matcher = GreedyCOCOMatcher(score_source="det")
        (pred_idx, _), = det_matcher(outputs, targets)
        self.assertEqual(pred_idx.tolist(), [0])

        pair_matcher = GreedyCOCOMatcher(score_source="pair")
        (pred_idx, _), = pair_matcher(outputs, targets)
        self.assertEqual(pred_idx.tolist(), [1])

    def test_invalid_score_source_rejected(self):
        with self.assertRaises(ValueError):
            GreedyCOCOMatcher(score_source="oracle")
        with self.assertRaises(ValueError):
            GazeMAP(score_source="oracle")

    def test_face_gate_uses_det_score_not_pair(self):
        # det=0.9 passes the 0.5 gate while pair=0.45 would not; gaze is
        # correct, so the prediction must stay in the pool and become a TP.
        # A prediction must not escape accounting via a low self-assessment.
        outputs = {
            "pred_logits": torch.tensor([[[_logit(0.9)]]]),
            "pred_boxes": torch.tensor([[[0.3, 0.3, 0.2, 0.2]]]),
            "pred_gaze_heatmap": _heatmap(1, 1).view(1, 1, -1),
            "pred_gaze_quality": torch.tensor([[[_logit(0.5)]]]),
        }
        targets = [_target([[0.3, 0.3, 0.2, 0.2]], [[0.25, 0.25]])]

        pair_map = GazeMAP(
            gaze_heatmap_size=SIZE,
            face_score_threshold=0.5,
            score_source="pair",
            metric_name="gaze_map_pair",
        )
        pair_map(outputs, targets)
        self.assertAlmostEqual(
            pair_map.get_metrics()["gaze_map_pair"], 1.0, places=6
        )

    def test_detach_flag_blocks_trunk_gradients(self):
        from engine.gaze.decoder import EdgeGazeTransformer

        for detach, expect_trunk_grad in ((True, False), (False, True)):
            model = EdgeGazeTransformer(
                num_classes=1, hidden_dim=8, num_queries=2, feat_channels=[8],
                feat_strides=[8], num_levels=1, num_points=2, nhead=2,
                num_layers=2, dim_feedforward=16, num_denoising=0, reg_max=4,
                gaze_heatmap_size=SIZE, gaze_dim_feedforward=16,
                gaze_cross_attn_type="none",
                use_gaze_quality_head=True,
                detach_gaze_quality_head=detach,
            )
            model.train()
            out = model([torch.randn(1, 8, 4, 4)])
            out["pred_gaze_quality"].sum().backward()

            head_grad = model.gaze_quality_embed[0].layers[0].weight.grad
            trunk_grad = model.decoder.layers[0].self_attn.in_proj_weight.grad
            self.assertIsNotNone(head_grad, f"detach={detach}")
            if expect_trunk_grad:
                self.assertIsNotNone(trunk_grad, f"detach={detach}")
            else:
                self.assertIsNone(trunk_grad, f"detach={detach}")

    def test_metric_name_overrides(self):
        from engine.gaze.evaluation import GazeCocoEvaluation
        from engine.gaze.matcher import GazeMatcher

        evaluator = GazeCocoEvaluation(
            matcher=GazeMatcher(),
            gaze_heatmap_size=SIZE,
            include_watch_outside_ap=False,
            report_gaze_map_pair=True,
            gaze_map_det_metric_name="gaze_map_det",
            gaze_map_pair_metric_name="gaze_map_pair",
            gaze_map_face_score_threshold=0.0,
        )
        self.assertEqual(evaluator.gaze_map_eval.metric_name, "gaze_map_det")
        self.assertEqual(
            evaluator.gaze_map_pair_eval.metric_name, "gaze_map_pair"
        )


class NegativeSupervisionTest(unittest.TestCase):
    def _loss(self, negative_weight):
        return GazeQualityLoss(
            loss_weight=1.0,
            gaze_heatmap_size=SIZE,
            l2_threshold=0.15,
            negative_weight=negative_weight,
        )

    def _outputs(self, unmatched_q, unmatched_det=0.9):
        # query0 matched with a correct peak; query1 unmatched.
        return {
            "pred_logits": torch.tensor(
                [[[_logit(0.8)], [_logit(unmatched_det)]]]
            ),
            "pred_gaze_heatmap": torch.stack(
                [_heatmap(1, 1), _heatmap(3, 3)]
            ).unsqueeze(0),
            "pred_gaze_quality": torch.tensor([[[10.0], [unmatched_q]]]),
        }

    def _matched_only(self):
        targets = [_target([[0.3, 0.3, 0.2, 0.2]], [[0.25, 0.25]])]
        indices = [(torch.tensor([0]), torch.tensor([0]))]
        idx = (torch.tensor([0]), torch.tensor([0]))
        return targets, indices, idx

    def test_weight_zero_ignores_unmatched_queries(self):
        targets, indices, idx = self._matched_only()
        loss_high = self._loss(0.0)(
            self._outputs(unmatched_q=50.0),
            targets,
            indices,
            src_permutation_idx=idx,
            num_boxes=1,
        )
        loss_low = self._loss(0.0)(
            self._outputs(unmatched_q=-50.0),
            targets,
            indices,
            src_permutation_idx=idx,
            num_boxes=1,
        )
        self.assertAlmostEqual(loss_high.item(), loss_low.item(), places=6)

    def test_unmatched_query_pushed_toward_zero(self):
        targets, indices, idx = self._matched_only()
        confident = self._loss(1.0)(
            self._outputs(unmatched_q=10.0),
            targets,
            indices,
            src_permutation_idx=idx,
            num_boxes=1,
        )
        suppressed = self._loss(1.0)(
            self._outputs(unmatched_q=-10.0),
            targets,
            indices,
            src_permutation_idx=idx,
            num_boxes=1,
        )
        self.assertGreater(confident.item(), 5.0)
        self.assertLess(suppressed.item(), 1e-3)

    def test_negative_term_scales_with_det_score(self):
        targets, indices, idx = self._matched_only()
        high_det = self._loss(1.0)(
            self._outputs(unmatched_q=10.0, unmatched_det=0.9),
            targets,
            indices,
            src_permutation_idx=idx,
            num_boxes=1,
        )
        low_det = self._loss(1.0)(
            self._outputs(unmatched_q=10.0, unmatched_det=0.01),
            targets,
            indices,
            src_permutation_idx=idx,
            num_boxes=1,
        )
        self.assertGreater(high_det.item(), 50 * low_det.item())

    def test_det_score_receives_no_gradient(self):
        targets, indices, idx = self._matched_only()
        logits = torch.tensor(
            [[[_logit(0.8)], [_logit(0.9)]]], requires_grad=True
        )
        quality = torch.tensor([[[10.0], [5.0]]], requires_grad=True)
        outputs = {
            "pred_logits": logits,
            "pred_gaze_heatmap": torch.stack(
                [_heatmap(1, 1), _heatmap(3, 3)]
            ).unsqueeze(0),
            "pred_gaze_quality": quality,
        }
        loss = self._loss(1.0)(
            outputs, targets, indices, src_permutation_idx=idx, num_boxes=1
        )
        loss.backward()
        self.assertIsNone(logits.grad)
        # Gradient ascent on the unmatched logit is positive -> descent
        # pushes sigma(q) toward 0.
        self.assertGreater(quality.grad[0, 1, 0].item(), 0.0)

    def test_no_matches_still_penalizes_negatives(self):
        targets = [_target([[0.3, 0.3, 0.2, 0.2]], [[0.25, 0.25]])]
        empty = torch.empty(0, dtype=torch.int64)
        indices = [(empty, empty)]
        idx = (empty, empty)
        outputs = self._outputs(unmatched_q=10.0)

        with_neg = self._loss(1.0)(
            outputs, targets, indices, src_permutation_idx=idx, num_boxes=1
        )
        without_neg = self._loss(0.0)(
            outputs, targets, indices, src_permutation_idx=idx, num_boxes=1
        )
        self.assertGreater(with_neg.item(), 1.0)
        self.assertAlmostEqual(without_neg.item(), 0.0, places=6)

    def test_watch_outside_matched_query_is_not_a_negative(self):
        # query1 is matched to a watch-outside GT: it must stay excluded from
        # both the positive term and the negative term.
        targets = [
            _target(
                [[0.3, 0.3, 0.2, 0.2]] * 2,
                [[0.25, 0.25]] * 2,
                watch_outside=[0, 1],
            )
        ]
        indices = [(torch.tensor([0, 1]), torch.tensor([0, 1]))]
        idx = (torch.tensor([0, 0]), torch.tensor([0, 1]))

        loss = self._loss(1.0)(
            self._outputs(unmatched_q=123.0),
            targets,
            indices,
            src_permutation_idx=idx,
            num_boxes=2,
        )
        loss_changed = self._loss(1.0)(
            self._outputs(unmatched_q=-123.0),
            targets,
            indices,
            src_permutation_idx=idx,
            num_boxes=2,
        )
        self.assertAlmostEqual(loss.item(), loss_changed.item(), places=6)


if __name__ == "__main__":
    unittest.main()
