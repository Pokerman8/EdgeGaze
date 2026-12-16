"""Malformed model predictions count as errors; annotation corruption still fails."""
import unittest

from evaluation.detection import Protocol, evaluate_records


def prediction(box, score=0.9):
    return {"bbox_xyxy": box, "score": score, "gaze_xy": [0.5, 0.5], "inout_score": 0.9}


def record(predictions):
    return {"image_id": "invalid-geometry-fixture", "image_size": [64, 64],
        "predictions": predictions,
        "targets": [{"bbox_xyxy": [0.1, 0.1, 0.3, 0.3], "gaze_points": [[0.5, 0.5]],
                     "gaze_valid": True, "inside": True, "outside_valid": False}],
        "ignore_boxes": [[0, 0, 1, 1]]}


def evaluate(row, **kwargs):
    return evaluate_records([row], Protocol(auc_protocols=(), **kwargs))


class InvalidGeometryTests(unittest.TestCase):
    def test_inverted_prediction_is_high_score_fp_not_repaired_or_dropped(self):
        row = record([prediction([0.3, 0.1, 0.1, 0.3]),
                      prediction([0.1, 0.1, 0.3, 0.3], score=0.8)])
        result = evaluate(row)
        track = result["tracks"]["ap_candidates"]
        self.assertEqual(track["predictions"], 2)
        self.assertEqual(track["heads_matched"], 1)
        self.assertEqual(track["invalid_geometry_predictions"], 1)
        self.assertEqual(track["negative_extent_predictions"], 1)
        self.assertEqual(track["head_ap"]["false_positives"], 1)
        self.assertEqual(track["fixed_identity_pair_ap"]["false_positives"], 1)
        self.assertEqual(track["fixed_identity_pair_ap"]["ap_all_points"], 0.5)
        self.assertEqual(result["invalid_prediction_geometry_policy"]["diagnostic_candidates_excluded"], 1)

    def test_all_inverted_predictions_leave_gt_as_misses(self):
        result = evaluate(record([prediction([0.3, 0.3, 0.1, 0.1])]))
        track = result["tracks"]["deployment"]
        self.assertEqual(track["heads_missed"], 1)
        self.assertEqual(track["gaze_pairs_missed"], 1)
        self.assertEqual(track["pair_success_recall"], 0)
        self.assertIsNone(track["conditional_gaze"]["distance_to_mean_gt"])
        for diagnostic in result["hungarian_diagnostics"].values():
            self.assertEqual(diagnostic["assigned"], 0)
            self.assertEqual(diagnostic["invalid_candidates_excluded"], 1)

    def test_nonfinite_box_is_fp_without_consulting_its_gaze(self):
        pred = prediction([float("nan"), 0.1, 0.3, 0.3])
        pred["gaze_xy"] = [float("nan"), float("nan")]
        result = evaluate(record([pred]))
        track = result["tracks"]["deployment"]
        self.assertEqual(track["nonfinite_box_predictions"], 1)
        self.assertEqual(track["head_ap"]["false_positives"], 1)
        self.assertEqual(track["heads_missed"], 1)

    def test_invalid_geometry_cannot_be_ignored_even_at_zero_ignore_threshold(self):
        row = record([prediction([0.3, 0.1, 0.1, 0.3])])
        track = evaluate(row, ignore_mode=True, ignore_iou=0)["tracks"]["deployment"]
        self.assertEqual(track["ignored_predictions"], 0)
        self.assertEqual(track["fixed_identity_pair_ap"]["false_positives"], 1)

    def test_zero_area_is_counted_separately_as_invalid(self):
        result = evaluate(record([prediction([0.1, 0.1, 0.1, 0.3])]))
        self.assertEqual(result["totals"]["zero_extent_predictions_raw"], 1)
        self.assertEqual(result["totals"]["invalid_geometry_predictions_raw"], 1)
        self.assertEqual(result["tracks"]["deployment"]["head_recall"], 0)

    def test_low_score_invalid_affects_ap_track_and_not_fixed_deployment(self):
        row = record([prediction([0.1, 0.1, 0.3, 0.3]),
                      prediction([0.3, 0.1, 0.1, 0.3], score=0.01)])
        result = evaluate(row)
        self.assertEqual(result["tracks"]["ap_candidates"]["invalid_geometry_predictions"], 1)
        self.assertEqual(result["tracks"]["deployment"]["invalid_geometry_predictions"], 0)
        self.assertEqual(result["tracks"]["ap_candidates"]["head_ap"]["false_positives"], 1)

    def test_valid_extent_outside_image_is_not_clipped_or_marked_invalid(self):
        # Stay clear of the exact IoU=.5 floating-point boundary; this fixture
        # checks valid out-of-image geometry, not threshold rounding policy.
        row = record([prediction([-0.05, 0.1, 0.3, 0.3])])
        result = evaluate(row)
        self.assertEqual(result["totals"]["invalid_geometry_predictions_raw"], 0)
        self.assertEqual(result["tracks"]["deployment"]["heads_matched"], 1)

    def test_invalid_target_still_raises_instead_of_mutating_gt(self):
        row = record([prediction([0.1, 0.1, 0.3, 0.3])])
        row["targets"][0]["bbox_xyxy"] = [0.3, 0.1, 0.1, 0.3]
        with self.assertRaisesRegex(ValueError, "invalid target"):
            evaluate(row)


if __name__ == "__main__":
    unittest.main()
