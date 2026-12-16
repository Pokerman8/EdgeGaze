import pickle
import tempfile
import unittest
from pathlib import Path

import torch
from PIL import Image

from engine.gaze.dataset import ChildPlayGazeDataset, GOORealDataset
from engine.gaze.hgttr.criteria.evals.GazeHeatmapNativeAUC import (
    GazeHeatmapNativeAUC,
    _chong_tolerance_map,
)


def _write_goo(root, width=192, height=108):
    root = Path(root)
    (root / "finalrealdatasetImgsV3").mkdir()
    Image.new("RGB", (width, height)).save(root / "finalrealdatasetImgsV3" / "0.jpg")
    record = {
        "filename": "finalrealdatasetImgsV3/0.jpg",
        "width": width,
        "height": height,
        # 640x480 annotation frame: two objects then the head box.
        "ann": {"bboxes": [[0, 0, 10, 10], [20, 20, 30, 30], [320, 120, 400, 240]],
                "labels": [3, 7, -1]},
        "gaze_item": 3, "gazeIdx": 0,
        "gaze_cx": 64, "gaze_cy": 96, "hx": 360, "hy": 180,
        "seg": None, "cam": 0, "occluded": False, "person_num": 1, "split": "testdense",
    }
    with open(root / "testrealhumansNew.pickle", "wb") as fh:
        pickle.dump([record], fh)


def _write_childplay(root, width=200, height=100):
    root = Path(root)
    clip = "abc_11-20"
    (root / "annotations" / "test").mkdir(parents=True)
    (root / "images" / clip).mkdir(parents=True)
    for frame in (1, 2):
        Image.new("RGB", (width, height)).save(root / "images" / clip / f"abc_{10 + frame}.jpg")
    (root / "annotations" / "test" / f"{clip}.csv").write_text(
        "clip,frame,person_id,bbox_x,bbox_y,bbox_width,bbox_height,gaze_class,gaze_x,gaze_y,is_child\n"
        f"{clip},1,1,10,10,20,20,inside_visible,100.0,50.0,1\n"
        f"{clip},1,2,100,10,20,20,outside_frame,-1.0,-1.0,0\n"
        f"{clip},1,3,150,60,20,20,gaze_shift,-1.0,-1.0,1\n"
        f"{clip},2,1,10,10,20,20,inside_uncertain,-1.0,-1.0,1\n",
        encoding="utf-8",
    )


class GOORealDatasetTest(unittest.TestCase):
    def test_official_pickle_is_rescaled_from_640x480(self):
        with tempfile.TemporaryDirectory() as root:
            _write_goo(root)
            dataset = GOORealDataset(root, split="testdense", image_size=64)
            self.assertEqual(len(dataset), 1)
            _, target = dataset[0]
            image, coco = dataset.load_item(0)
            self.addCleanup(image.close)

        # head box [320,120,400,240] in 640x480 -> normalized cxcywh
        torch.testing.assert_close(
            target["boxes"], torch.tensor([[0.5625, 0.375, 0.125, 0.25]])
        )
        torch.testing.assert_close(
            target["gaze_points"][0, 0], torch.tensor([64 / 640, 96 / 480])
        )
        self.assertEqual(target["gaze_points_padding"][0, 0].item(), False)
        self.assertEqual(target["gaze_watch_outside"].tolist(), [[0]])
        self.assertEqual(target["has_gaze_gt"].tolist(), [True])
        self.assertEqual(target["has_outside_gt"].tolist(), [True])
        self.assertEqual(target["is_aux"].tolist(), [False])
        # like GazeFollow/VAT, the transforms report the resized (square) size
        self.assertEqual(target["img_size"].tolist(), [[64.0, 64.0]])
        self.assertEqual(target["orig_size"].tolist(), [108, 192])
        self.assertEqual(image.size, (192, 108))
        self.assertEqual(coco["boxes"].shape, (1, 4))

    def test_rejects_training_mode_and_unknown_split(self):
        with tempfile.TemporaryDirectory() as root:
            _write_goo(root)
            with self.assertRaises(ValueError):
                GOORealDataset(root, is_train=True)
            with self.assertRaises(ValueError):
                GOORealDataset(root, split="dense")


class ChildPlayGazeDatasetTest(unittest.TestCase):
    def test_standard_classes_scored_and_other_classes_kept_as_aux(self):
        with tempfile.TemporaryDirectory() as root:
            _write_childplay(root)
            dataset = ChildPlayGazeDataset(root, split="test", image_size=100)
            # frame 2 only has an inside_uncertain person -> skipped
            self.assertEqual(len(dataset), 1)
            self.assertEqual(dataset.num_frames_without_scored_person, 1)
            self.assertEqual(dataset.keys, ["images/abc_11-20/abc_11.jpg"])
            _, target = dataset[0]

        self.assertEqual(len(target["boxes"]), 3)
        self.assertEqual(target["is_aux"].tolist(), [False, False, True])
        self.assertEqual(target["has_gaze_gt"].tolist(), [True, False, False])
        self.assertEqual(target["has_outside_gt"].tolist(), [True, True, False])
        self.assertEqual(target["gaze_watch_outside"].squeeze(1).tolist(), [0, 1, 0])
        torch.testing.assert_close(target["gaze_points"][0, 0], torch.tensor([0.5, 0.5]))
        self.assertTrue(target["gaze_points_padding"][1].all())
        # outside person gets an empty heatmap, inside person a peaked one
        self.assertEqual(target["gaze_heatmaps"][1].max().item(), 0.0)
        self.assertGreater(target["gaze_heatmaps"][0].max().item(), 0.9)

    def test_unscored_heads_can_be_dropped(self):
        with tempfile.TemporaryDirectory() as root:
            _write_childplay(root)
            dataset = ChildPlayGazeDataset(
                root, split="test", image_size=100, include_unscored_heads_as_aux=False
            )
            _, target = dataset[0]
            image, coco = dataset.load_item(0)
            self.addCleanup(image.close)
        self.assertEqual(len(target["boxes"]), 2)
        self.assertEqual(coco["boxes"].shape, (2, 4))

    def test_only_standard_classes_may_be_scored(self):
        with tempfile.TemporaryDirectory() as root:
            _write_childplay(root)
            with self.assertRaises(ValueError):
                ChildPlayGazeDataset(root, scored_gaze_classes=("gaze_shift",))


class NativeAUCTest(unittest.TestCase):
    def _run(self, protocol, heatmap, point):
        metric = GazeHeatmapNativeAUC(gaze_heatmap_size=64, protocol=protocol)
        outputs = {"pred_gaze_heatmap": heatmap.flatten()[None, None]}
        target = {
            "image_id": torch.tensor(0),
            "gaze_points": torch.tensor([[point]], dtype=torch.float32),
            "gaze_points_padding": torch.tensor([[False]]),
        }
        metric(outputs, [target], [(torch.tensor([0]), torch.tensor([0]))])
        return metric.get_metrics()["gazehta_native_auc"]

    def test_tolerance_map_matches_reference_geometry(self):
        region = _chong_tolerance_map(64, [(0.5, 0.5)], 3)
        # 6*sigma+1 = 19 cells wide, anchored with int() truncation at 32-9=23
        self.assertEqual(region.sum().item(), 19 * 19)
        self.assertEqual(region[23:42, 23:42].sum().item(), 19 * 19)
        clipped = _chong_tolerance_map(64, [(0.0, 0.0)], 3)
        self.assertEqual(clipped.sum().item(), 10 * 10)

    @staticmethod
    def _blob(cx, cy, sigma=6.0, size=64):
        ys, xs = torch.meshgrid(torch.arange(size), torch.arange(size), indexing="ij")
        return torch.exp(-((xs - cx) ** 2 + (ys - cy) ** 2) / (2 * sigma**2))

    def test_gaussian_tolerance_rewards_mass_inside_region(self):
        # A blob centred on the GT ranks (almost) every tolerance cell above the
        # cells outside the 19x19 region; a blob in the far corner does not.
        centred = self._run("gaussian_tolerance", self._blob(32, 32), (0.5, 0.5))
        misplaced = self._run("gaussian_tolerance", self._blob(4, 4), (0.5, 0.5))
        self.assertGreater(centred, 0.95)
        # rank-based: a far blob still orders region cells above even farther
        # cells, so it lands near chance rather than near zero
        self.assertLess(misplaced, 0.75)
        self.assertGreater(centred, misplaced)
        # A single spike ties with the zero background inside the region, so
        # the tolerance AUC (unlike the pixel AUC) does not reward it.
        spike = torch.zeros(64, 64)
        spike[32, 32] = 1.0
        self.assertAlmostEqual(
            self._run("gaussian_tolerance", spike, (0.5, 0.5)), 0.5 + 0.5 / 361, places=4
        )

    def test_grid_protocol_scores_on_5x5_cells(self):
        good = torch.zeros(64, 64)
        good[32, 32] = 1.0  # cell (2, 2) for a point at (0.5, 0.5)
        self.assertEqual(self._run("grid", good, (0.5, 0.5)), 1.0)
        # GT in the last cell (clamped index 4) while the mass sits in cell (2, 2)
        self.assertLess(self._run("grid", good, (0.999, 0.999)), 0.5)
        # Bilinear point-sampling (as cv2.resize INTER_LINEAR) never sees a
        # spike between sample positions: the 5x5 map is all zeros -> tie 0.5.
        unseen = torch.zeros(64, 64)
        unseen[0, 0] = 1.0
        self.assertEqual(self._run("grid", unseen, (0.5, 0.5)), 0.5)


if __name__ == "__main__":
    unittest.main()
