import unittest

import torch

from engine.gaze.evaluation import GazeCocoEvaluation
from engine.gaze.hgttr.criteria.evals.GazeMAP import GazeMAP
from engine.gaze.matcher import GazeMatcher


def _heatmap(x, y, size=4):
    heatmap = torch.zeros(size, size)
    heatmap[y, x] = 1.0
    return heatmap.flatten()


def _target(boxes, has_gaze_gt, gaze_points, gaze_ignore_boxes=None):
    num_targets = len(boxes)
    has_gaze_gt = torch.tensor(has_gaze_gt, dtype=torch.bool)
    target = {
        "image_id": torch.tensor(0),
        "boxes": torch.tensor(boxes, dtype=torch.float32),
        "labels": torch.zeros(num_targets, dtype=torch.int64),
        "has_gaze_gt": has_gaze_gt,
        "has_outside_gt": torch.zeros(num_targets, dtype=torch.bool),
        "gaze_points": torch.tensor(gaze_points, dtype=torch.float32).view(
            num_targets, 1, 2
        ),
        "gaze_points_padding": (~has_gaze_gt).view(num_targets, 1),
        "gaze_watch_outside": torch.zeros(num_targets, 1, dtype=torch.int64),
        "img_size": torch.tensor([[4.0, 4.0]]).repeat(num_targets, 1),
    }
    if gaze_ignore_boxes is not None:
        target["gaze_ignore_boxes"] = torch.tensor(
            gaze_ignore_boxes,
            dtype=torch.float32,
        ).reshape(-1, 4)
    return target


def _outputs(boxes, logits, heatmaps, face_logits=None):
    outputs = {
        "pred_boxes": torch.tensor([boxes], dtype=torch.float32),
        "pred_logits": torch.tensor([[logits]], dtype=torch.float32).transpose(1, 2),
        "pred_gaze_heatmap": torch.stack(heatmaps).unsqueeze(0),
    }
    if face_logits is not None:
        outputs["pred_face_logits"] = torch.tensor(
            [face_logits],
            dtype=torch.float32,
        )
    return outputs


class _RecordingMatcher:
    def __init__(self):
        self.target_counts = []

    def __call__(self, outputs, targets):
        self.target_counts.append([len(target["boxes"]) for target in targets])
        return [
            (
                torch.arange(
                    min(outputs["pred_boxes"].shape[1], len(target["boxes"])),
                    dtype=torch.int64,
                ),
                torch.arange(
                    min(outputs["pred_boxes"].shape[1], len(target["boxes"])),
                    dtype=torch.int64,
                ),
            )
            for target in targets
        ]


class GazeMAPTest(unittest.TestCase):
    def test_face_class_head_filters_queries_independently_of_quality_score(self):
        metric = GazeMAP(gaze_heatmap_size=4, use_face_class_head=True)
        target = _target([[0.5, 0.5, 0.4, 0.4]], [True], [[0.5, 0.5]])
        outputs = _outputs(
            [[0.5, 0.5, 0.4, 0.4], [0.5, 0.5, 0.4, 0.4]],
            [10.0, -10.0],
            [_heatmap(0, 0), _heatmap(2, 2)],
            face_logits=[[-2.0, 2.0], [2.0, -2.0]],
        )

        metric(outputs, [target])

        self.assertAlmostEqual(metric.get_metrics()["gaze_map"], 1.0)

    def test_face_class_predictions_are_ranked_by_face_logit(self):
        metric = GazeMAP(gaze_heatmap_size=4, use_face_class_head=True)
        target = _target([[0.5, 0.5, 0.4, 0.4]], [True], [[0.5, 0.5]])
        outputs = _outputs(
            [[0.5, 0.5, 0.4, 0.4], [0.5, 0.5, 0.4, 0.4]],
            [0.0, 0.0],
            [_heatmap(0, 0), _heatmap(2, 2)],
            face_logits=[[2.0, 1.9], [1.0, -10.0]],
        )

        metric(outputs, [target])

        self.assertAlmostEqual(metric.get_metrics()["gaze_map"], 0.5)

    def test_predictions_below_face_score_threshold_are_filtered(self):
        metric = GazeMAP(gaze_heatmap_size=4)
        target = _target([[0.5, 0.5, 0.4, 0.4]], [True], [[0.5, 0.5]])
        outputs = _outputs(
            [[0.5, 0.5, 0.4, 0.4], [0.5, 0.5, 0.4, 0.4]],
            [-1.0, 1.0],
            [_heatmap(0, 0), _heatmap(2, 2)],
        )

        metric(outputs, [target])

        self.assertAlmostEqual(metric.get_metrics()["gaze_map"], 1.0)

    def test_face_score_threshold_is_configurable(self):
        metric = GazeMAP(gaze_heatmap_size=4, face_score_threshold=0.2)
        target = _target([[0.5, 0.5, 0.4, 0.4]], [True], [[0.5, 0.5]])
        outputs = _outputs(
            [[0.5, 0.5, 0.4, 0.4], [0.5, 0.5, 0.4, 0.4]],
            [-0.5, -1.0],
            [_heatmap(0, 0), _heatmap(2, 2)],
        )

        metric(outputs, [target])

        self.assertAlmostEqual(metric.get_metrics()["gaze_map"], 0.5)

    def test_face_score_threshold_must_be_a_probability(self):
        with self.assertRaises(ValueError):
            GazeMAP(face_score_threshold=1.1)

    def test_ignore_iou_threshold_must_be_a_probability(self):
        with self.assertRaises(ValueError):
            GazeMAP(ignore_iou_threshold=-0.1)

    def test_high_score_wrong_gaze_reduces_image_ap(self):
        metric = GazeMAP(gaze_heatmap_size=4)
        target = _target([[0.5, 0.5, 0.4, 0.4]], [True], [[0.5, 0.5]])
        outputs = _outputs(
            [[0.5, 0.5, 0.4, 0.4], [0.5, 0.5, 0.4, 0.4]],
            [5.0, 4.0],
            [_heatmap(0, 0), _heatmap(2, 2)],
        )

        metric(outputs, [target])

        self.assertAlmostEqual(metric.get_metrics()["gaze_map"], 0.5)

    def test_duplicate_detections_can_repeatedly_hit_the_same_gt(self):
        metric = GazeMAP(gaze_heatmap_size=4)
        target = _target([[0.5, 0.5, 0.4, 0.4]], [True], [[0.5, 0.5]])
        outputs = _outputs(
            [[0.5, 0.5, 0.4, 0.4], [0.5, 0.5, 0.4, 0.4]],
            [5.0, 4.0],
            [_heatmap(2, 2), _heatmap(2, 2)],
        )

        metric(outputs, [target])

        self.assertAlmostEqual(metric.get_metrics()["gaze_map"], 1.0)

    def test_face_without_gaze_is_not_a_map_target(self):
        metric = GazeMAP(gaze_heatmap_size=4)
        target = _target(
            [[0.25, 0.5, 0.2, 0.2], [0.75, 0.5, 0.2, 0.2]],
            [True, False],
            [[0.5, 0.5], [99.0, 99.0]],
        )
        outputs = _outputs(
            [[0.75, 0.5, 0.2, 0.2], [0.25, 0.5, 0.2, 0.2]],
            [6.0, 5.0],
            [_heatmap(0, 0), _heatmap(2, 2)],
        )

        metric(outputs, [target])

        self.assertAlmostEqual(metric.get_metrics()["gaze_map"], 0.5)

    def test_metric_averages_per_image_ap(self):
        metric = GazeMAP(gaze_heatmap_size=4)
        target = _target([[0.5, 0.5, 0.4, 0.4]], [True], [[0.5, 0.5]])
        perfect = _outputs(
            [[0.5, 0.5, 0.4, 0.4]],
            [5.0],
            [_heatmap(2, 2)],
        )
        wrong_then_correct = _outputs(
            [[0.5, 0.5, 0.4, 0.4], [0.5, 0.5, 0.4, 0.4]],
            [5.0, 4.0],
            [_heatmap(0, 0), _heatmap(2, 2)],
        )

        metric(perfect, [target])
        metric(wrong_then_correct, [target])

        self.assertAlmostEqual(metric.get_metrics()["gaze_map"], 0.75)

    def test_image_without_gaze_gt_contributes_zero_ap(self):
        metric = GazeMAP(gaze_heatmap_size=4)
        target = _target([[0.5, 0.5, 0.4, 0.4]], [False], [[99.0, 99.0]])
        outputs = _outputs(
            [[0.5, 0.5, 0.4, 0.4]],
            [5.0],
            [_heatmap(2, 2)],
        )

        metric(outputs, [target])

        self.assertAlmostEqual(metric.get_metrics()["gaze_map"], 0.0)

    def test_aux_ignore_removes_prediction_before_ap_accumulation(self):
        metric = GazeMAP(
            gaze_heatmap_size=4,
            metric_name="gaze_map_ignore_aux",
            ignore_box_key="gaze_ignore_boxes",
        )
        target = _target(
            [[0.25, 0.5, 0.2, 0.2]],
            [True],
            [[0.5, 0.5]],
            gaze_ignore_boxes=[[0.75, 0.5, 0.2, 0.2]],
        )
        outputs = _outputs(
            [[0.75, 0.5, 0.2, 0.2], [0.25, 0.5, 0.2, 0.2]],
            [6.0, 5.0],
            [_heatmap(0, 0), _heatmap(2, 2)],
        )

        metric(outputs, [target])

        self.assertAlmostEqual(
            metric.get_metrics()["gaze_map_ignore_aux"],
            1.0,
        )

    def test_wrong_gaze_on_official_box_is_not_ignored(self):
        metric = GazeMAP(
            gaze_heatmap_size=4,
            metric_name="gaze_map_ignore_aux",
            ignore_box_key="gaze_ignore_boxes",
        )
        target = _target(
            [[0.5, 0.5, 0.4, 0.4]],
            [True],
            [[0.5, 0.5]],
            gaze_ignore_boxes=[[0.5, 0.5, 0.4, 0.4]],
        )
        outputs = _outputs(
            [[0.5, 0.5, 0.4, 0.4], [0.5, 0.5, 0.4, 0.4]],
            [6.0, 5.0],
            [_heatmap(0, 0), _heatmap(2, 2)],
        )

        metric(outputs, [target])

        self.assertAlmostEqual(
            metric.get_metrics()["gaze_map_ignore_aux"],
            0.5,
        )

    def test_ignore_metric_matches_legacy_metric_without_ignore_boxes(self):
        legacy_metric = GazeMAP(gaze_heatmap_size=4)
        ignore_metric = GazeMAP(
            gaze_heatmap_size=4,
            metric_name="gaze_map_ignore_aux",
            ignore_box_key="gaze_ignore_boxes",
        )
        target = _target(
            [[0.5, 0.5, 0.4, 0.4]],
            [True],
            [[0.5, 0.5]],
            gaze_ignore_boxes=[],
        )
        outputs = _outputs(
            [[0.5, 0.5, 0.4, 0.4], [0.5, 0.5, 0.4, 0.4]],
            [6.0, 5.0],
            [_heatmap(0, 0), _heatmap(2, 2)],
        )

        legacy_metric(outputs, [target])
        ignore_metric(outputs, [target])

        self.assertAlmostEqual(
            ignore_metric.get_metrics()["gaze_map_ignore_aux"],
            legacy_metric.get_metrics()["gaze_map"],
        )

    def test_ignore_metric_requires_explicit_ignore_boxes(self):
        metric = GazeMAP(
            gaze_heatmap_size=4,
            metric_name="gaze_map_ignore_aux",
            ignore_box_key="gaze_ignore_boxes",
        )
        target = _target([[0.5, 0.5, 0.4, 0.4]], [True], [[0.5, 0.5]])
        outputs = _outputs(
            [[0.5, 0.5, 0.4, 0.4]],
            [5.0],
            [_heatmap(2, 2)],
        )

        with self.assertRaisesRegex(KeyError, "gaze_ignore_boxes"):
            metric(outputs, [target])

    def test_prediction_outside_official_and_ignore_boxes_remains_fp(self):
        metric = GazeMAP(
            gaze_heatmap_size=4,
            metric_name="gaze_map_ignore_aux",
            ignore_box_key="gaze_ignore_boxes",
        )
        target = _target(
            [[0.25, 0.5, 0.2, 0.2]],
            [True],
            [[0.5, 0.5]],
            gaze_ignore_boxes=[[0.75, 0.5, 0.2, 0.2]],
        )
        outputs = _outputs(
            [[0.5, 0.15, 0.1, 0.1], [0.25, 0.5, 0.2, 0.2]],
            [6.0, 5.0],
            [_heatmap(0, 0), _heatmap(2, 2)],
        )

        metric(outputs, [target])

        self.assertAlmostEqual(metric.get_metrics()["gaze_map_ignore_aux"], 0.5)
        self.assertEqual(
            metric.get_metrics()["gaze_map_ignore_aux_ignored_predictions"],
            0.0,
        )

    def test_all_predictions_can_be_ignored_without_nan(self):
        metric = GazeMAP(
            gaze_heatmap_size=4,
            metric_name="gaze_map_ignore_aux",
            ignore_box_key="gaze_ignore_boxes",
        )
        target = _target(
            [[0.25, 0.5, 0.2, 0.2]],
            [True],
            [[0.5, 0.5]],
            gaze_ignore_boxes=[[0.75, 0.5, 0.2, 0.2]],
        )
        outputs = _outputs(
            [[0.75, 0.5, 0.2, 0.2]],
            [6.0],
            [_heatmap(0, 0)],
        )

        metric(outputs, [target])
        metrics = metric.get_metrics()

        self.assertEqual(metrics["gaze_map_ignore_aux"], 0.0)
        self.assertEqual(metrics["gaze_map_ignore_aux_ignored_predictions"], 1.0)

    def test_evaluator_reports_one_canonical_gaze_map(self):
        evaluator = GazeCocoEvaluation(
            matcher=GazeMatcher(),
            gaze_heatmap_size=4,
            include_watch_outside_ap=False,
            bbox_num_top_queries=1,
            use_coco_greedy_eval=True,
        )
        target = _target([[0.5, 0.5, 0.4, 0.4]], [True], [[0.5, 0.5]])
        outputs = _outputs(
            [[0.5, 0.5, 0.4, 0.4]],
            [5.0],
            [_heatmap(2, 2)],
        )

        evaluator(outputs, [target])
        metrics = evaluator.get_metrics()

        self.assertAlmostEqual(metrics["gaze_map"], 1.0)
        self.assertNotIn("gaze_map_coco", metrics)
        self.assertAlmostEqual(metrics["gaze_point_avg_distance"], 0.0)
        self.assertAlmostEqual(metrics["gaze_point_min_distance"], 0.0)
        self.assertAlmostEqual(metrics["gaze_heatmap_auc"], 1.0)
        self.assertNotIn("gaze_map_ignore_aux", metrics)

    def test_evaluator_passes_face_score_threshold_to_canonical_map(self):
        evaluator = GazeCocoEvaluation(
            matcher=GazeMatcher(),
            gaze_heatmap_size=4,
            gaze_map_face_score_threshold=0.2,
            include_watch_outside_ap=False,
            bbox_num_top_queries=1,
            use_coco_greedy_eval=True,
        )
        target = _target([[0.5, 0.5, 0.4, 0.4]], [True], [[0.5, 0.5]])
        outputs = _outputs(
            [[0.5, 0.5, 0.4, 0.4], [0.5, 0.5, 0.4, 0.4]],
            [-0.5, -1.0],
            [_heatmap(0, 0), _heatmap(2, 2)],
        )

        evaluator(outputs, [target])
        metrics = evaluator.get_metrics()

        self.assertAlmostEqual(metrics["gaze_map"], 0.5)

    def test_coco_only_evaluator_still_reports_canonical_gaze_map(self):
        evaluator = GazeCocoEvaluation(
            matcher=GazeMatcher(),
            gaze_heatmap_size=4,
            include_watch_outside_ap=False,
            bbox_num_top_queries=1,
            use_hungarian_gaze_eval=False,
            use_coco_greedy_eval=True,
        )
        target = _target([[0.5, 0.5, 0.4, 0.4]], [True], [[0.5, 0.5]])
        outputs = _outputs(
            [[0.5, 0.5, 0.4, 0.4]],
            [5.0],
            [_heatmap(2, 2)],
        )

        evaluator(outputs, [target])
        metrics = evaluator.get_metrics()

        self.assertAlmostEqual(metrics["gaze_map"], 1.0)
        self.assertNotIn("gaze_map_coco", metrics)
        self.assertIn("gaze_heatmap_auc_coco", metrics)

    def test_evaluator_reports_single_independent_aux_ignore_metric(self):
        evaluator = GazeCocoEvaluation(
            matcher=GazeMatcher(),
            gaze_heatmap_size=4,
            report_gaze_map_ignore_aux=True,
            include_watch_outside_ap=False,
            bbox_num_top_queries=1,
            use_coco_greedy_eval=True,
        )
        target = _target(
            [[0.25, 0.5, 0.2, 0.2]],
            [True],
            [[0.5, 0.5]],
            gaze_ignore_boxes=[[0.75, 0.5, 0.2, 0.2]],
        )
        outputs = _outputs(
            [[0.75, 0.5, 0.2, 0.2], [0.25, 0.5, 0.2, 0.2]],
            [6.0, 5.0],
            [_heatmap(0, 0), _heatmap(2, 2)],
        )

        evaluator(outputs, [target])
        metrics = evaluator.get_metrics()

        self.assertAlmostEqual(metrics["gaze_map"], 0.5)
        self.assertAlmostEqual(metrics["gaze_map_ignore_aux"], 1.0)
        self.assertEqual(
            metrics["gaze_map_ignore_aux_ignored_predictions"],
            1.0,
        )
        self.assertEqual(metrics["gaze_map_ignore_aux_ignore_boxes"], 1.0)
        self.assertNotIn("gaze_map_ignore_aux_coco", metrics)

    def test_evaluator_reports_aux_ignore_iou_sensitivity_metrics(self):
        evaluator = GazeCocoEvaluation(
            matcher=GazeMatcher(),
            gaze_heatmap_size=4,
            report_gaze_map_ignore_aux=True,
            gaze_map_ignore_aux_iou_thresholds=[0.3, 0.5, 0.7],
            include_watch_outside_ap=False,
            bbox_num_top_queries=2,
        )
        target = _target(
            [[0.2, 0.5, 0.2, 0.2]],
            [True],
            [[0.5, 0.5]],
            gaze_ignore_boxes=[[0.7, 0.5, 0.2, 0.2]],
        )
        outputs = _outputs(
            [[0.78, 0.5, 0.2, 0.2], [0.2, 0.5, 0.2, 0.2]],
            [6.0, 5.0],
            [_heatmap(0, 0), _heatmap(2, 2)],
        )

        evaluator(outputs, [target])
        metrics = evaluator.get_metrics()

        self.assertAlmostEqual(metrics["gaze_map_ignore_aux_iou30"], 1.0)
        self.assertAlmostEqual(metrics["gaze_map_ignore_aux_iou50"], 0.5)
        self.assertAlmostEqual(metrics["gaze_map_ignore_aux_iou70"], 0.5)
        self.assertEqual(
            metrics["gaze_map_ignore_aux_iou30_ignored_predictions"],
            1.0,
        )
        self.assertEqual(
            metrics["gaze_map_ignore_aux_iou50_ignored_predictions"],
            0.0,
        )

    def test_aux_bbox_targets_do_not_compete_in_gaze_metric_matching(self):
        matcher = _RecordingMatcher()
        evaluator = GazeCocoEvaluation(
            matcher=matcher,
            gaze_heatmap_size=4,
            include_watch_outside_ap=False,
            bbox_num_top_queries=1,
        )
        target = _target(
            [[0.25, 0.5, 0.2, 0.2], [0.75, 0.5, 0.2, 0.2]],
            [True, False],
            [[0.5, 0.5], [99.0, 99.0]],
        )
        outputs = _outputs(
            [[0.25, 0.5, 0.2, 0.2]],
            [5.0],
            [_heatmap(2, 2)],
        )

        evaluator(outputs, [target])

        # One legacy matched-metric call plus one GazeHTA call. The auxiliary
        # target must be excluded from both.
        self.assertEqual(matcher.target_counts, [[1], [1]])


if __name__ == "__main__":
    unittest.main()
