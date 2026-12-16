import unittest

import torch

from engine.gaze.evaluation import GazeCocoEvaluation
from engine.gaze.hgttr.criteria.evals.GazePairAccuracy import GazePairAccuracy
from engine.gaze.hgttr.criteria.evals.GazeWatchOutsideAP import GazeWatchOutsideAP
from engine.gaze.hgttr.criteria.evals._records import mean_recorded_values


def _heatmap(x, y, size=4):
    heatmap = torch.zeros(size, size)
    heatmap[y, x] = 1.0
    return heatmap.flatten()


def _target(
    boxes,
    gaze_points,
    watch_outside=None,
    has_gaze_gt=None,
    has_outside_gt=None,
):
    num_targets = len(boxes)
    if watch_outside is None:
        watch_outside = [False] * num_targets
    if has_gaze_gt is None:
        has_gaze_gt = [not outside for outside in watch_outside]
    if has_outside_gt is None:
        has_outside_gt = [False] * num_targets
    has_gaze_gt = torch.tensor(has_gaze_gt, dtype=torch.bool)
    return {
        "image_id": torch.tensor(0),
        "boxes": torch.tensor(boxes, dtype=torch.float32),
        "labels": torch.zeros(num_targets, dtype=torch.int64),
        "has_gaze_gt": has_gaze_gt,
        "has_outside_gt": torch.tensor(has_outside_gt, dtype=torch.bool),
        "gaze_points": torch.tensor(gaze_points, dtype=torch.float32).view(
            num_targets, 1, 2
        ),
        "gaze_points_padding": (~has_gaze_gt).view(num_targets, 1),
        "gaze_watch_outside": torch.tensor(
            watch_outside, dtype=torch.int64
        ).view(num_targets, 1),
        "img_size": torch.tensor([[4.0, 4.0]]).repeat(num_targets, 1),
    }


def _outputs(boxes, heatmaps):
    num_queries = len(boxes)
    return {
        "pred_boxes": torch.tensor([boxes], dtype=torch.float32),
        "pred_logits": torch.full((1, num_queries, 1), 10.0),
        "pred_gaze_heatmap": torch.stack(heatmaps).unsqueeze(0),
        "pred_gaze_watch_outside": torch.zeros(1, num_queries, 1),
    }


def _indices(num_matched):
    return [(torch.arange(num_matched), torch.arange(num_matched))]


class _RecordingMatcher:
    def __init__(self):
        self.target_counts = []

    def __call__(self, outputs, targets):
        self.target_counts.append([len(target["boxes"]) for target in targets])
        return [
            (
                torch.arange(len(target["boxes"]), dtype=torch.int64),
                torch.arange(len(target["boxes"]), dtype=torch.int64),
            )
            for target in targets
        ]


class GazePairAccuracyTest(unittest.TestCase):
    def test_in_frame_hit_requires_iou_and_gaze_distance(self):
        metric = GazePairAccuracy(gaze_heatmap_size=4)
        target = _target([[0.5, 0.5, 0.4, 0.4]], [[0.5, 0.5]])
        outputs = _outputs([[0.5, 0.5, 0.4, 0.4]], [_heatmap(2, 2)])

        metric(outputs, [target], _indices(1))

        self.assertAlmostEqual(metric.get_metrics()["gaze_pair_accuracy"], 1.0)

    def test_in_frame_gaze_distance_miss(self):
        metric = GazePairAccuracy(gaze_heatmap_size=4)
        target = _target([[0.5, 0.5, 0.4, 0.4]], [[0.5, 0.5]])
        outputs = _outputs([[0.5, 0.5, 0.4, 0.4]], [_heatmap(0, 0)])

        metric(outputs, [target], _indices(1))

        self.assertAlmostEqual(metric.get_metrics()["gaze_pair_accuracy"], 0.0)

    def test_in_frame_iou_miss_despite_perfect_gaze(self):
        metric = GazePairAccuracy(gaze_heatmap_size=4)
        target = _target([[0.7, 0.7, 0.2, 0.2]], [[0.5, 0.5]])
        outputs = _outputs([[0.1, 0.1, 0.1, 0.1]], [_heatmap(2, 2)])

        metric(outputs, [target], _indices(1))

        self.assertAlmostEqual(metric.get_metrics()["gaze_pair_accuracy"], 0.0)

    def test_watch_outside_ignores_gaze_heatmap(self):
        metric = GazePairAccuracy(gaze_heatmap_size=4)
        target = _target(
            [[0.5, 0.5, 0.4, 0.4]],
            [[0.0, 0.0]],
            watch_outside=[True],
            has_outside_gt=[True],
        )
        outputs = _outputs([[0.5, 0.5, 0.4, 0.4]], [_heatmap(0, 0)])

        metric(outputs, [target], _indices(1))

        self.assertAlmostEqual(metric.get_metrics()["gaze_pair_accuracy"], 1.0)

    def test_accuracy_averages_over_instances(self):
        metric = GazePairAccuracy(gaze_heatmap_size=4)
        target = _target(
            [[0.3, 0.3, 0.2, 0.2], [0.7, 0.7, 0.2, 0.2]],
            [[0.5, 0.5], [0.5, 0.5]],
        )
        outputs = _outputs(
            [[0.3, 0.3, 0.2, 0.2], [0.7, 0.7, 0.2, 0.2]],
            [_heatmap(2, 2), _heatmap(0, 0)],
        )

        metric(outputs, [target], _indices(2))

        self.assertAlmostEqual(metric.get_metrics()["gaze_pair_accuracy"], 0.5)

    def test_accuracy_weights_every_person_equally_across_images(self):
        metric = GazePairAccuracy(gaze_heatmap_size=4)

        one_person_target = _target(
            [[0.5, 0.5, 0.4, 0.4]],
            [[0.5, 0.5]],
        )
        one_person_target["image_id"] = torch.tensor(10)
        one_person_outputs = _outputs(
            [[0.5, 0.5, 0.4, 0.4]],
            [_heatmap(2, 2)],
        )
        metric(one_person_outputs, [one_person_target], _indices(1))

        three_person_target = _target(
            [
                [0.2, 0.2, 0.1, 0.1],
                [0.5, 0.5, 0.1, 0.1],
                [0.8, 0.8, 0.1, 0.1],
            ],
            [[0.5, 0.5]] * 3,
        )
        three_person_target["image_id"] = torch.tensor(20)
        three_person_outputs = _outputs(
            [[0.9, 0.1, 0.05, 0.05]] * 3,
            [_heatmap(0, 0)] * 3,
        )
        metric(three_person_outputs, [three_person_target], _indices(3))

        # One hit among four people. A per-image average would incorrectly be 0.5.
        self.assertAlmostEqual(metric.get_metrics()["gaze_pair_accuracy"], 0.25)

    def test_shared_mean_helper_flattens_people_before_averaging(self):
        # Avg/Min distance, AUC, and head-gaze pair accuracy all use this path.
        self.assertAlmostEqual(
            mean_recorded_values({10: [1.0], 20: [0.0, 0.0, 0.0]}),
            0.25,
        )

    def test_watch_outside_ap_pools_people_across_the_dataset(self):
        metric = GazeWatchOutsideAP()

        first = _target(
            [[0.5, 0.5, 0.2, 0.2]],
            [[0.0, 0.0]],
            watch_outside=[True],
            has_outside_gt=[True],
        )
        first["image_id"] = torch.tensor(10)
        first_outputs = _outputs([[0.5, 0.5, 0.2, 0.2]], [_heatmap(0, 0)])
        first_outputs["pred_gaze_watch_outside"] = torch.tensor([[[0.9]]])
        metric(first_outputs, [first], _indices(1))

        second = _target(
            [[0.2, 0.2, 0.1, 0.1]] * 3,
            [[0.0, 0.0]] * 3,
            watch_outside=[False, True, False],
            has_outside_gt=[True, True, True],
        )
        second["image_id"] = torch.tensor(20)
        second_outputs = _outputs(
            [[0.2, 0.2, 0.1, 0.1]] * 3,
            [_heatmap(0, 0)] * 3,
        )
        second_outputs["pred_gaze_watch_outside"] = torch.tensor(
            [[[0.8], [0.7], [0.1]]]
        )
        metric(second_outputs, [second], _indices(3))

        self.assertAlmostEqual(
            metric.get_metrics()["gaze_watch_outside_ap"],
            (1.0 + 2.0 / 3.0) / 2.0,
            places=6,
        )

    def test_iou_exactly_at_threshold_is_a_miss(self):
        # GazeHTA uses strict inequalities (HeadGazePairAP.py:108).
        metric = GazePairAccuracy(gaze_heatmap_size=4)
        # pred xyxy (0, 0, 0.5, 0.5) vs target xyxy (0, 0, 0.5, 0.25): IoU = 0.5
        target = _target([[0.25, 0.125, 0.5, 0.25]], [[0.5, 0.5]])
        outputs = _outputs([[0.25, 0.25, 0.5, 0.5]], [_heatmap(2, 2)])

        metric(outputs, [target], _indices(1))

        self.assertAlmostEqual(metric.get_metrics()["gaze_pair_accuracy"], 0.0)

    def test_evaluator_matches_pair_accuracy_on_all_annotated_instances(self):
        matcher = _RecordingMatcher()
        evaluator = GazeCocoEvaluation(
            matcher=matcher,
            gaze_heatmap_size=4,
            use_hungarian_gaze_eval=False,
            use_coco_greedy_eval=False,
            report_gazehta_metrics=True,
        )
        # GazeFollow-test style flags: in-frame GT, watch-outside GT, aux face.
        target = _target(
            [
                [0.3, 0.3, 0.2, 0.2],
                [0.7, 0.7, 0.2, 0.2],
                [0.5, 0.1, 0.1, 0.1],
            ],
            [[0.5, 0.5], [0.0, 0.0], [0.0, 0.0]],
            watch_outside=[False, True, False],
            has_gaze_gt=[True, False, False],
            has_outside_gt=[False, True, False],
        )
        target["is_aux"] = torch.tensor([False, False, True])
        outputs = _outputs(
            [
                [0.3, 0.3, 0.2, 0.2],
                [0.7, 0.7, 0.2, 0.2],
                [0.5, 0.1, 0.1, 0.1],
            ],
            [_heatmap(2, 2), _heatmap(0, 0), _heatmap(0, 0)],
        )
        outputs["pred_gaze_watch_outside"] = torch.tensor(
            [[[0.1], [0.9], [0.0]]]
        )

        evaluator(outputs, [target])
        metrics = evaluator.get_metrics()

        # All GazeHTA metrics share this one match over the two official people.
        self.assertEqual(matcher.target_counts, [[2]])
        self.assertAlmostEqual(metrics["gazehta_auc"], 1.0)
        self.assertAlmostEqual(metrics["gazehta_avg_distance"], 0.0)
        self.assertAlmostEqual(metrics["gazehta_map"], 1.0)
        self.assertAlmostEqual(metrics["gazehta_watch_outside_ap"], 1.0)
        self.assertNotIn("gazehta_min_distance", metrics)

    def test_dataset_configs_choose_the_same_metric_sets_as_gazehta(self):
        matcher = _RecordingMatcher()
        gazefollow = GazeCocoEvaluation(
            matcher=matcher,
            include_watch_outside_ap=False,
        )
        vat = GazeCocoEvaluation(
            matcher=matcher,
            include_watch_outside_ap=True,
        )

        self.assertEqual(
            set(gazefollow.gazehta_evals),
            {
                "gazehta_auc",
                "gazehta_avg_distance",
                "gazehta_min_distance",
                "gazehta_map",
            },
        )
        self.assertEqual(
            set(vat.gazehta_evals),
            {
                "gazehta_auc",
                "gazehta_avg_distance",
                "gazehta_map",
                "gazehta_watch_outside_ap",
            },
        )


if __name__ == "__main__":
    unittest.main()
