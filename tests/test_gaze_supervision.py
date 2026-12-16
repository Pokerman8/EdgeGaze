import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn

from engine.edgecrafter.matcher import HungarianMatcher
from engine.gaze.criterion import GazeCriterion
from engine.gaze.decoder import EdgeGazeTransformer
from engine.gaze.ecdet_criterion import EdgeGazeECDetCriterion
from engine.gaze.hgttr.criteria.evals._records import synchronize_image_records
from engine.gaze.hgttr.criteria.losses.GazeHeatmapLoss import GazeHeatmapLoss
from engine.gaze.hgttr.criteria.losses.GazeWatchOutsideLoss import GazeWatchOutsideLoss
from engine.gaze.match_utils import filter_matched_indices, get_target_mask
from engine.gaze.matcher import GazeMatcher


class GazeSupervisionMaskTest(unittest.TestCase):
    def test_face_class_loss_marks_unmatched_queries_as_no_object(self):
        class FixedMatcher:
            def __call__(self, outputs, targets):
                return {
                    "indices": [
                        (torch.tensor([1]), torch.tensor([0])),
                        (torch.tensor([0, 2]), torch.tensor([0, 1])),
                    ]
                }

        criterion = object.__new__(EdgeGazeECDetCriterion)
        nn.Module.__init__(criterion)
        criterion.matcher = FixedMatcher()
        criterion.gaze_losses = nn.ModuleDict()
        criterion.loss_face_class_weight = 1

        face_logits = torch.tensor(
            [
                [[0.2, 0.8], [1.0, -1.0], [-0.5, 0.5]],
                [[0.7, -0.3], [0.1, 0.9], [0.4, -0.4]],
            ],
            requires_grad=True,
        )
        outputs = {
            "pred_logits": torch.zeros(2, 3, 1),
            "pred_gaze_heatmap": torch.zeros(2, 3, 4),
            "pred_gaze_watch_outside": torch.zeros(2, 3, 1),
            "pred_face_logits": face_logits,
        }
        targets = [
            {"boxes": torch.zeros(1, 4)},
            {"boxes": torch.zeros(2, 4)},
        ]

        loss = criterion._compute_gaze_loss_group(outputs, targets)[
            "loss_face_class"
        ]
        expected_targets = torch.tensor([[1, 0, 1], [0, 1, 0]])
        expected = torch.nn.functional.cross_entropy(
            face_logits.transpose(1, 2),
            expected_targets,
        )

        torch.testing.assert_close(loss, expected)
        loss.backward()
        self.assertGreater(face_logits.grad.abs().sum().item(), 0)

    def test_gaze_matcher_accepts_negative_predicted_box_sizes(self):
        matcher = GazeMatcher()
        outputs = {
            "pred_logits": torch.zeros(1, 1, 1),
            "pred_boxes": torch.tensor([[[0.5, 0.5, -0.2, 0.2]]]),
        }
        target = {
            "boxes": torch.tensor([[0.5, 0.5, 0.2, 0.2]]),
            "labels": torch.zeros(1, dtype=torch.int64),
        }

        indices = matcher(outputs, [target])

        torch.testing.assert_close(indices[0][0], torch.tensor([0]))
        torch.testing.assert_close(indices[0][1], torch.tensor([0]))

    def test_filter_matched_indices_uses_requested_supervision(self):
        targets = [
            {
                "boxes": torch.zeros(3, 4),
                "has_gaze_gt": torch.tensor([True, False, True]),
                "has_outside_gt": torch.tensor([True, True, False]),
            }
        ]
        indices = [(torch.tensor([4, 5, 6]), torch.tensor([0, 1, 2]))]

        gaze_indices = filter_matched_indices(indices, targets, "has_gaze_gt")
        outside_indices = filter_matched_indices(indices, targets, "has_outside_gt")

        torch.testing.assert_close(gaze_indices[0][0], torch.tensor([4, 6]))
        torch.testing.assert_close(gaze_indices[0][1], torch.tensor([0, 2]))
        torch.testing.assert_close(outside_indices[0][0], torch.tensor([4, 5]))
        torch.testing.assert_close(outside_indices[0][1], torch.tensor([0, 1]))

    def test_invalid_mask_shape_fails_fast(self):
        with self.assertRaises(ValueError):
            get_target_mask(
                {
                    "boxes": torch.zeros(2, 4),
                    "has_gaze_gt": torch.tensor([[True, False]]),
                },
                "has_gaze_gt",
            )

    def test_aux_dummy_heatmap_does_not_change_gaze_matching(self):
        matcher = GazeMatcher(
            cost_class_coeff=0,
            cost_bbox_coeff=0,
            cost_gaze_heatmap_coeff=1,
        )
        outputs = {
            "pred_logits": torch.zeros(1, 2, 1),
            "pred_boxes": torch.tensor(
                [[[0.5, 0.5, 0.2, 0.2], [0.5, 0.5, 0.2, 0.2]]]
            ),
            "pred_gaze_heatmap": torch.tensor([[[0.0, 0.0], [1.0, 1.0]]]),
        }
        target = {
            "boxes": torch.tensor(
                [[0.5, 0.5, 0.2, 0.2], [0.5, 0.5, 0.2, 0.2]]
            ),
            "labels": torch.zeros(2, dtype=torch.int64),
            "gaze_heatmaps": torch.tensor([[0.0, 0.0], [100.0, 100.0]]),
            "gaze_watch_outside": torch.zeros(2, 1, dtype=torch.int64),
            "has_gaze_gt": torch.tensor([True, False]),
            "has_outside_gt": torch.tensor([True, False]),
        }

        first = matcher(outputs, [target])
        target["gaze_heatmaps"][1] = torch.tensor([-100.0, 200.0])
        second = matcher(outputs, [target])

        torch.testing.assert_close(first[0][0], second[0][0])
        torch.testing.assert_close(first[0][1], second[0][1])

    def test_nan_aux_heatmap_is_masked_before_matching(self):
        matcher = GazeMatcher(
            cost_class_coeff=0,
            cost_bbox_coeff=0,
            cost_gaze_heatmap_coeff=1,
        )
        outputs = {
            "pred_logits": torch.zeros(1, 2, 1),
            "pred_boxes": torch.tensor(
                [[[0.25, 0.5, 0.2, 0.2], [0.75, 0.5, 0.2, 0.2]]]
            ),
            "pred_gaze_heatmap": torch.tensor([[[0.0, 0.0], [1.0, 1.0]]]),
        }
        target = {
            "boxes": outputs["pred_boxes"][0].clone(),
            "labels": torch.zeros(2, dtype=torch.int64),
            "gaze_heatmaps": torch.tensor([[0.0, 0.0], [float("nan"), 1.0]]),
            "has_gaze_gt": torch.tensor([True, False]),
        }

        indices = matcher(outputs, [target])

        self.assertEqual(len(indices[0][0]), 2)

    def test_ecdet_matcher_masks_aux_gaze_cost(self):
        matcher = HungarianMatcher(
            weight_dict={"cost_gaze_heatmap": 1},
            use_focal_loss=True,
        )
        outputs = {
            "pred_logits": torch.zeros(1, 2, 1),
            "pred_boxes": torch.tensor(
                [[[0.5, 0.5, 0.2, 0.2], [0.5, 0.5, 0.2, 0.2]]]
            ),
            "pred_gaze_heatmap": torch.tensor([[[0.0, 0.0], [1.0, 1.0]]]),
        }
        target = {
            "boxes": torch.tensor(
                [[0.5, 0.5, 0.2, 0.2], [0.5, 0.5, 0.2, 0.2]]
            ),
            "labels": torch.zeros(2, dtype=torch.int64),
            "gaze_heatmaps": torch.tensor([[0.0, 0.0], [100.0, 100.0]]),
            "gaze_watch_outside": torch.zeros(2, 1, dtype=torch.int64),
            "has_gaze_gt": torch.tensor([True, False]),
            "has_outside_gt": torch.tensor([True, False]),
        }

        first = matcher(outputs, [target])["indices"]
        target["gaze_heatmaps"][1] = torch.tensor([-100.0, 200.0])
        second = matcher(outputs, [target])["indices"]

        torch.testing.assert_close(first[0][0], second[0][0])
        torch.testing.assert_close(first[0][1], second[0][1])

    def test_ecdet_matcher_supports_l2_gaze_cost(self):
        outputs = {
            "pred_logits": torch.zeros(1, 2, 1),
            "pred_boxes": torch.tensor(
                [[[0.65, 0.5, 0.2, 0.2], [0.5, 0.5, 0.2, 0.2]]]
            ),
            "pred_gaze_heatmap": torch.tensor(
                [[[1.0, 0.0, 0.0, 0.0], [0.6, 0.6, 0.6, 0.6]]]
            ),
        }
        target = {
            "boxes": torch.tensor([[0.5, 0.5, 0.2, 0.2]]),
            "labels": torch.zeros(1, dtype=torch.int64),
            "gaze_heatmaps": torch.zeros(1, 4),
            "has_gaze_gt": torch.tensor([True]),
        }
        weights = {"cost_bbox": 1, "cost_gaze_heatmap": 1}

        mse_indices = HungarianMatcher(weight_dict=weights)(outputs, [target])["indices"]
        l2_indices = HungarianMatcher(
            weight_dict=weights,
            gaze_heatmap_cost_type="l2",
        )(outputs, [target])["indices"]

        torch.testing.assert_close(mse_indices[0][0], torch.tensor([1]))
        torch.testing.assert_close(l2_indices[0][0], torch.tensor([0]))

    def test_gaze_criterion_is_invariant_to_aux_dummy_labels(self):
        criterion = GazeCriterion(
            matcher=GazeMatcher(
                cost_class_coeff=1,
                cost_bbox_coeff=1,
                cost_gaze_heatmap_coeff=1,
                cost_gaze_watch_outside_coeff=1,
            ),
            gaze_heatmap_size=2,
            loss_gaze_coord_weight=1,
        )
        outputs = {
            "pred_logits": torch.tensor([[[5.0], [5.0]]]),
            "pred_boxes": torch.tensor(
                [[[0.25, 0.5, 0.2, 0.2], [0.75, 0.5, 0.2, 0.2]]]
            ),
            "pred_gaze_heatmap": torch.tensor(
                [[[0.0, 0.0, 0.0, 1.0], [1.0, 0.0, 0.0, 0.0]]]
            ),
            "pred_gaze_watch_outside": torch.tensor([[[0.2], [-0.4]]]),
        }
        target = {
            "boxes": outputs["pred_boxes"][0].clone(),
            "labels": torch.zeros(2, dtype=torch.int64),
            "gaze_heatmaps": torch.tensor(
                [[[0.0, 0.0], [0.0, 1.0]], [[0.0, 0.0], [0.0, 0.0]]]
            ),
            "gaze_points": torch.tensor([[[0.5, 0.5]], [[0.0, 0.0]]]),
            "gaze_points_padding": torch.tensor([[False], [True]]),
            "gaze_watch_outside": torch.tensor([[0], [0]]),
            "has_gaze_gt": torch.tensor([True, False]),
            "has_outside_gt": torch.tensor([True, False]),
        }

        first = criterion(outputs, [target])
        target["gaze_heatmaps"][1] = float("nan")
        target["gaze_points"][1] = float("nan")
        target["gaze_watch_outside"][1] = 1
        second = criterion(outputs, [target])

        for name in ("loss_gaze_heatmap", "loss_gaze_coord", "loss_gaze_watch_outside"):
            torch.testing.assert_close(first[name], second[name])

    def test_image_record_sync_deduplicates_sampler_padding(self):
        records = {0: [1.0]}
        with patch(
            "engine.gaze.hgttr.criteria.evals._records.dist_utils.all_gather",
            return_value=[records, {0: [9.0], 1: [3.0]}],
        ):
            merged = synchronize_image_records(records)

        self.assertEqual(merged, {0: [1.0], 1: [3.0]})

    def test_gaze_losses_use_supplied_global_denominator(self):
        outputs = {
            "pred_logits": torch.zeros(1, 1, 1),
            "pred_gaze_heatmap": torch.zeros(1, 1, 4),
            "pred_gaze_watch_outside": torch.zeros(1, 1, 1),
        }
        target = {
            "gaze_heatmaps": torch.ones(1, 2, 2),
            "gaze_points": torch.tensor([[[0.5, 0.5]]]),
            "gaze_points_padding": torch.tensor([[False]]),
            "gaze_watch_outside": torch.tensor([[0]]),
        }
        indices = [(torch.tensor([0]), torch.tensor([0]))]
        kwargs = {
            "src_permutation_idx": (torch.tensor([0]), torch.tensor([0])),
            "num_boxes": torch.tensor(2.0),
        }

        heatmap_loss = GazeHeatmapLoss(gaze_heatmap_size=2)(
            outputs,
            [target],
            indices,
            **kwargs,
        )
        outside_loss = GazeWatchOutsideLoss()(
            outputs,
            [target],
            indices,
            **kwargs,
        )

        self.assertAlmostEqual(heatmap_loss.item(), 0.5)
        self.assertAlmostEqual(outside_loss.item(), 0.3465736, places=6)

    def test_gaze_dn_respects_each_supervision_mask(self):
        criterion = object.__new__(EdgeGazeECDetCriterion)
        nn.Module.__init__(criterion)
        criterion.gaze_heatmap_loss = GazeHeatmapLoss(gaze_heatmap_size=2)
        criterion.use_unified_gaze_field = False
        criterion.loss_gaze_dn_heatmap_weight = 1
        criterion.loss_gaze_dn_coord_weight = 1
        criterion.loss_gaze_dn_watch_outside_weight = 1

        dn_outputs = {
            "pred_gaze_heatmap": torch.tensor(
                [[[0.0, 0.0, 0.0, 1.0]] * 3],
                requires_grad=True,
            ),
            "pred_gaze_watch_outside": torch.tensor(
                [[[0.0], [0.0], [0.0]]],
                requires_grad=True,
            ),
            "target_indices": torch.tensor([[0, 1, 2]]),
            "valid_mask": torch.tensor([[True, True, True]]),
        }
        target = {
            "gaze_heatmaps": torch.tensor(
                [
                    [[0.0, 0.0], [0.0, 1.0]],
                    [[1.0, 0.0], [0.0, 0.0]],
                    [[0.0, 1.0], [0.0, 0.0]],
                ]
            ),
            "gaze_points": torch.tensor(
                [[[0.5, 0.5]], [[0.0, 0.0]], [[1.0, 1.0]]]
            ),
            "gaze_points_padding": torch.tensor([[False], [True], [True]]),
            "gaze_watch_outside": torch.tensor([[0], [1], [0]]),
            "has_gaze_gt": torch.tensor([True, False, False]),
            "has_outside_gt": torch.tensor([True, True, False]),
        }

        first = criterion._compute_gaze_dn_loss_group(dn_outputs, [target])
        other_rank_counts = iter((2.0, 2.0, 1.0))

        def add_other_rank_count(count):
            count.add_(next(other_rank_counts))

        with (
            patch(
                "engine.gaze.ecdet_criterion.is_dist_available_and_initialized",
                return_value=True,
            ),
            patch("engine.gaze.ecdet_criterion.get_world_size", return_value=2),
            patch(
                "engine.gaze.ecdet_criterion.torch.distributed.all_reduce",
                side_effect=add_other_rank_count,
            ),
        ):
            distributed = criterion._compute_gaze_dn_loss_group(dn_outputs, [target])

        torch.testing.assert_close(
            distributed["loss_gaze_dn_heatmap"],
            first["loss_gaze_dn_heatmap"] / 1.5,
        )
        torch.testing.assert_close(
            distributed["loss_gaze_dn_coord"],
            first["loss_gaze_dn_coord"] / 1.5,
        )
        torch.testing.assert_close(
            distributed["loss_gaze_dn_watch_outside"],
            first["loss_gaze_dn_watch_outside"] * (2.0 / 1.5),
        )

        target["gaze_heatmaps"][1:] = float("nan")
        target["gaze_points"][1:] = float("nan")
        target["gaze_watch_outside"][2] = 1
        second = criterion._compute_gaze_dn_loss_group(dn_outputs, [target])

        for name in first:
            torch.testing.assert_close(first[name], second[name])

    def test_gaze_dn_inputs_skip_bbox_only_targets(self):
        decoder = SimpleNamespace(
            use_gaze_point_denoising=True,
            gaze_point_denoising_include_outside=True,
            gaze_point_noise_scale=0.0,
        )
        target = {
            "labels": torch.zeros(3, dtype=torch.int64),
            "gaze_points": torch.tensor(
                [[[0.5, 0.5]], [[0.0, 0.0]], [[1.0, 1.0]]]
            ),
            "gaze_points_padding": torch.tensor([[False], [True], [True]]),
            "gaze_watch_outside": torch.tensor([[0], [1], [0]]),
            "has_gaze_gt": torch.tensor([True, False, False]),
            "has_outside_gt": torch.tensor([True, True, False]),
        }

        result = EdgeGazeTransformer._get_gaze_point_denoising_inputs(
            decoder,
            [target],
            {"dn_num_split": (6, 1), "dn_num_group": 1},
            device=torch.device("cpu"),
            dtype=torch.float32,
        )

        self.assertEqual(result["valid_mask"].nonzero().tolist(), [[0, 0], [0, 1]])
        self.assertEqual(result["target_indices"][0, :3].tolist(), [0, 1, -1])


if __name__ == "__main__":
    unittest.main()
