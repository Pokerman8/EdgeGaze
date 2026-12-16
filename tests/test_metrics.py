"""Synthetic cases exercise errors that old matched-only metrics cannot detect."""
import copy
import unittest

import numpy as np

from evaluation.detection import (
    Protocol, binary_auc, box_iou, evaluate_records, gaze_peak,
    global_ap, heatmap_auc, score_iou_association,
)


def target(box=(0.1, 0.1, 0.3, 0.3), gaze=(0.5, 0.5), inside=True,
           gaze_valid=True, outside_valid=False, **kwargs):
    return {"bbox_xyxy": list(box), "gaze_points": [list(gaze)] if gaze_valid else [],
            "inside": inside, "gaze_valid": gaze_valid,
            "outside_valid": outside_valid, **kwargs}


def prediction(box=(0.1, 0.1, 0.3, 0.3), gaze=(0.5, 0.5), score=0.9,
               inout_score=0.9):
    return {"bbox_xyxy": list(box), "gaze_xy": list(gaze),
            "score": score, "inout_score": inout_score}


def record(predictions=(), targets=(), image_id="one", ignore_boxes=()):
    return {"image_id": image_id, "image_size": [64, 64],
            "predictions": list(predictions), "targets": list(targets),
            "ignore_boxes": list(ignore_boxes)}


def evaluate(rows, **kwargs):
    return evaluate_records(rows, Protocol(auc_protocols=(), **kwargs))


class DetectionFirstTests(unittest.TestCase):
    def test_duplicate_cannot_repair_wrong_high_score_gaze(self):
        row = record([prediction(gaze=(0, 0)), prediction(score=0.8)], [target()])
        result = evaluate([row])
        track = result["tracks"]["deployment"]
        self.assertEqual(track["heads_matched"], 1)
        self.assertEqual(track["duplicate_predictions"], 1)
        self.assertEqual(track["pair_successes"], 0)
        self.assertEqual(track["fixed_identity_pair_ap"]["false_positives"], 2)
        self.assertEqual(track["fixed_identity_pair_ap"]["ap_all_points"], 0)
        self.assertAlmostEqual(track["conditional_gaze"]["distance_to_mean_gt"], np.sqrt(0.5))
        # Explicitly demonstrates why the target-dependent diagnostic differs.
        self.assertEqual(result["hungarian_diagnostics"]["gaze100_out5"]["historical_matched_pair_hit"], 1)
        self.assertEqual(result["hungarian_diagnostics"]["gaze0_out0"]["historical_matched_pair_hit"], 0)

    def test_missed_gt_stays_in_global_denominator(self):
        row = record([prediction()], [target(), target(box=(0.6, 0.6, 0.8, 0.8))])
        track = evaluate([row])["tracks"]["deployment"]
        self.assertEqual(track["heads_missed"], 1)
        self.assertEqual(track["gaze_pairs_missed"], 1)
        self.assertEqual(track["head_recall"], 0.5)
        self.assertEqual(track["pair_success_recall"], 0.5)
        self.assertEqual(track["fixed_identity_pair_ap"]["ap_all_points"], 0.5)
        self.assertEqual(track["conditional_gaze"]["inside_coverage"], 0.5)
        self.assertEqual(track["conditional_gaze"]["distance_to_mean_gt"], 0)

    def test_outside_requires_predicted_outside(self):
        row = record([prediction(inout_score=0.9)],
                     [target(inside=False, gaze_valid=False, outside_valid=True)])
        result = evaluate([row])
        self.assertEqual(result["tracks"]["deployment"]["pair_successes"], 0)
        self.assertEqual(result["hungarian_diagnostics"]["gaze100_out5"]["historical_matched_pair_hit"], 1)
        row["predictions"][0]["inout_score"] = 0.1
        self.assertEqual(evaluate([row])["tracks"]["deployment"]["pair_successes"], 1)

    def test_inside_classification_checked_only_if_label_exists(self):
        row = record([prediction(inout_score=0.1)], [target(outside_valid=True)])
        self.assertEqual(evaluate([row])["tracks"]["deployment"]["pair_successes"], 0)
        row["targets"][0]["outside_valid"] = False  # GazeFollow has no out label.
        self.assertEqual(evaluate([row])["tracks"]["deployment"]["pair_successes"], 1)

    def test_no_forced_wrong_head_matches(self):
        row = record([prediction(box=(0.6, 0.6, 0.8, 0.8))], [target()])
        result = evaluate([row])
        self.assertEqual(result["tracks"]["deployment"]["heads_matched"], 0)
        self.assertIsNone(result["tracks"]["deployment"]["conditional_gaze"]["distance_to_mean_gt"])
        self.assertEqual(result["hungarian_diagnostics"]["gaze0_out0"]["assigned"], 1)
        self.assertEqual(result["hungarian_diagnostics"]["head_only_iou_gated"]["assigned"], 0)

    def test_identity_has_no_gaze_input(self):
        ious = np.array([[0.9, 0.7], [0.8, 0.6]])
        assignment = score_iou_association(ious, np.array([0.8, 0.9]), 0.5)
        np.testing.assert_equal(assignment, [1, 0])

    def test_ignore_cannot_erase_duplicate_official_head(self):
        row = record([prediction(), prediction(score=0.8),
                      prediction(box=(0.6, 0.6, 0.8, 0.8), score=0.7)], [target()],
                     ignore_boxes=[(0.1, 0.1, 0.3, 0.3), (0.6, 0.6, 0.8, 0.8)])
        strict = evaluate([row])["tracks"]["deployment"]
        ignored = evaluate([row], ignore_mode=True)["tracks"]["deployment"]
        self.assertEqual(strict["head_ap"]["false_positives"], 2)
        self.assertEqual(ignored["ignored_predictions"], 1)
        self.assertEqual(ignored["duplicate_predictions"], 1)
        self.assertEqual(ignored["head_ap"]["false_positives"], 1)
        self.assertEqual(ignored["fixed_identity_pair_ap"]["false_positives"], 1)

    def test_unscored_official_head_is_detection_positive(self):
        row = record([prediction()], [target(gaze_valid=False, head_valid=True, is_aux=True)])
        result = evaluate([row])["tracks"]["deployment"]
        self.assertEqual(result["heads_matched"], 1)
        self.assertEqual(result["head_ap"]["ap_all_points"], 1)
        self.assertEqual(result["pair_unscorable_predictions"], 1)
        self.assertIsNone(result["fixed_identity_pair_ap"]["ap_all_points"])

    def test_pseudo_aux_not_silently_promoted_to_gt(self):
        row = record([prediction()], [target(gaze_valid=False, is_aux=True)])
        result = evaluate([row])
        self.assertEqual(result["totals"]["heads_annotated"], 0)
        self.assertEqual(result["totals"]["targets_aux_excluded_from_official_gt"], 1)
        self.assertEqual(result["tracks"]["deployment"]["head_ap"]["false_positives"], 1)

    def test_global_ap_counts_fp_in_empty_image(self):
        result = evaluate([record([prediction(score=0.9)], [], image_id="empty"),
                           record([prediction(score=0.8)], [target()])])
        self.assertEqual(result["tracks"]["deployment"]["head_ap"]["ap_all_points"], 0.5)

    def test_fixed_threshold_does_not_change_ap_candidates(self):
        row = record([prediction(score=0.4)], [target()])
        result = evaluate([row])
        self.assertEqual(result["tracks"]["deployment"]["head_recall"], 0)
        self.assertEqual(result["tracks"]["ap_candidates"]["head_recall"], 1)

    def test_empty_predictions_and_empty_split(self):
        result = evaluate([record([], [target()])])
        self.assertEqual(result["tracks"]["deployment"]["head_ap"]["ap_all_points"], 0)
        empty = evaluate([record([], [])])
        self.assertIsNone(empty["tracks"]["deployment"]["head_recall"])
        self.assertEqual(evaluate([])["totals"]["images"], 0)

    def test_duplicate_image_id_rejected(self):
        with self.assertRaisesRegex(ValueError, "duplicate image_id"):
            evaluate([record(), record()])

    def test_invalid_gaze_padding_or_nonfinite_score_rejected(self):
        row = record([prediction()], [target(gaze=(-1, -1))])
        with self.assertRaises(ValueError):
            evaluate([row])
        row = record([prediction(score=float("nan"))], [target()])
        with self.assertRaises(ValueError):
            evaluate([row])

    def test_all_inout_labels_count_even_without_gaze_label(self):
        row = record([prediction()], [target(gaze_valid=False, outside_valid=True)])
        result = evaluate([row])["tracks"]["deployment"]
        self.assertEqual(result["inout_joint_accuracy"], 1)


class PrimitiveMetricTests(unittest.TestCase):
    def test_global_ap_envelope_and_ties(self):
        result = global_ap([(0.9, True), (0.8, False), (0.7, True)], 2)
        self.assertAlmostEqual(result["ap_all_points"], 5 / 6)
        a = global_ap([(0.9, True), (0.9, False)], 1)
        b = global_ap([(0.9, False), (0.9, True)], 1)
        self.assertEqual(a, b)
        self.assertEqual(a["ap_all_points"], 0.5)

    def test_binary_auc_ties_constant_and_rank_branch(self):
        from sklearn.metrics import roc_auc_score
        for n_pos in (1, 5, 40):
            rng = np.random.default_rng(123)
            scores = rng.integers(0, 5, size=100)
            labels = np.zeros(100, dtype=bool)
            labels[:n_pos] = True
            self.assertAlmostEqual(binary_auc(scores, labels), roc_auc_score(labels, scores))
        self.assertEqual(binary_auc([1, 1, 1], [1, 0, 0]), 0.5)
        self.assertIsNone(binary_auc([1], [1]))

    def test_heatmap_peak_normalization_and_mean_gt_formula(self):
        heatmap = np.zeros((4, 8))
        heatmap[2, 4] = 1
        np.testing.assert_equal(gaze_peak({"gaze_heatmap": heatmap}), [0.5, 0.5])
        row = record([prediction(gaze=(0.5, 0.5))], [target()])
        row["targets"][0]["gaze_points"] = [[0.1, 0.5], [0.9, 0.5]]
        self.assertAlmostEqual(evaluate([row])["tracks"]["deployment"]["conditional_gaze"]["distance_to_mean_gt"], 0)

    def test_native_auc_and_boundary_points(self):
        hm = np.zeros((5, 5), dtype=np.float32)
        hm[-1, -1] = 1
        cfg = Protocol(auc_protocols=())
        self.assertEqual(heatmap_auc(hm, [[1, 1]], [5, 5], "pixel", cfg), 1)
        self.assertEqual(heatmap_auc(hm, [[1, 1]], [5, 5], "grid", cfg), 1)
        constant = np.ones((64, 64), dtype=np.float32)
        self.assertEqual(heatmap_auc(constant, [[0.5, 0.5]], [64, 64], "gaussian_tolerance", cfg), 0.5)

    def test_box_iou_empty_zero_area_and_exact(self):
        self.assertEqual(box_iou([], []).shape, (0, 0))
        np.testing.assert_equal(box_iou([[0, 0, 0, 0]], [[0, 0, 1, 1]]), [[0]])
        np.testing.assert_equal(box_iou([[0, 0, 1, 1]], [[0, 0, 1, 1]]), [[1]])


if __name__ == "__main__":
    unittest.main()
