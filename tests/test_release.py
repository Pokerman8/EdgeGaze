import itertools
import tempfile
import unittest
from pathlib import Path

import torch

from edgegaze import PRIORS, config_for
from evaluation.validation import head_only_pairs, merge_records
from tools.prepare_splits import manifest


class ReleaseTests(unittest.TestCase):
    def test_all_prior_combinations_keep_full_model(self):
        reference = config_for("edgegaze_m").yaml_cfg
        for flags in itertools.product((0, 1), repeat=3):
            active = [name for name, flag in zip(PRIORS, flags) if flag]
            trial = config_for("edgegaze_m", priors=active).yaml_cfg
            self.assertEqual(reference["EdgeGazeTransformer"], trial["EdgeGazeTransformer"])
            for name, flag in zip(PRIORS, flags):
                self.assertEqual(trial["EdgeGazeECDetCriterion"][f"loss_saf_{name}_weight"], flag)

    def test_query_only_and_scene_ablation_are_distinct(self):
        query = config_for("edgegaze_m", "query_only").yaml_cfg["EdgeGazeTransformer"]
        scene = config_for("edgegaze_m", "no_scene").yaml_cfg["EdgeGazeTransformer"]
        self.assertFalse(query["use_saf"] or query["use_gaze_interaction"] or query["use_unified_gaze_field"])
        self.assertTrue(scene["use_saf"] and scene["use_gaze_interaction"] and scene["use_unified_gaze_field"])
        self.assertFalse(scene["saf_fuse"])

    def test_validation_selects_highest_scoring_valid_head(self):
        boxes = torch.tensor([[0.5, 0.5, 0.3, 0.3]] * 4)
        boxes[0, 2] = -0.3
        scores = torch.tensor([1., .5, .9, .0009])
        self.assertEqual(head_only_pairs(scores, boxes, boxes[1:2]), [(2, 0)])
        self.assertFalse(head_only_pairs(scores[3:], boxes[3:], boxes[1:2]))

    def test_validation_rejects_conflicting_duplicates(self):
        with self.assertRaises((ValueError, RuntimeError)):
            merge_records(({"same": {"success": 1}}, {"same": {"success": 0}}))

    def test_holdout_excludes_whole_images(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            train = root / "train_annotations_release.txt"
            test = root / "test_annotations_release.txt"
            held = root / "validation.txt"
            train.write_text("one,1\none,2\ntwo,1\n")
            held.write_text("one,2\n")
            test.write_text("three,1\n")
            split = manifest("gf", root, held)
            self.assertEqual(split["train_images"], ["two"])
            self.assertEqual(split["validation_images"], ["one"])
            test.write_text("two,1\n")
            with self.assertRaises(ValueError):
                manifest("gf", root, held)
