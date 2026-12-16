import unittest
from unittest import mock

import numpy as np
import torch
from PIL import Image

from engine.gaze.hgttr import transforms as gaze_transforms


class GazeCropTest(unittest.TestCase):
    def test_crop_ignores_padded_gaze_points(self):
        image = Image.new("RGB", (100, 100))
        target = {
            "boxes": torch.tensor([[40.0, 40.0, 60.0, 60.0]]),
            "gaze_ignore_boxes": torch.tensor([[45.0, 45.0, 55.0, 55.0]]),
            "gaze_points": torch.tensor([[[50.0, 50.0]], [[0.0, 0.0]]]),
            "gaze_points_padding": torch.tensor([[False], [True]]),
            "img_size": torch.tensor([100.0, 100.0]),
        }

        with mock.patch.object(np.random, "random_sample", return_value=0.0), mock.patch.object(
            np.random,
            "uniform",
            side_effect=lambda low, high: (low + high) / 2,
        ):
            cropped_image, cropped_target = gaze_transforms.crop(image, target, p=1.0)

        self.assertEqual(cropped_image.size, (60, 60))
        torch.testing.assert_close(
            cropped_target["boxes"],
            torch.tensor([[20.0, 20.0, 40.0, 40.0]]),
        )
        torch.testing.assert_close(
            cropped_target["gaze_ignore_boxes"],
            torch.tensor([[25.0, 25.0, 35.0, 35.0]]),
        )


class GazeIgnoreBoxesTransformTest(unittest.TestCase):
    def setUp(self):
        self.image = Image.new("RGB", (100, 50))
        self.target = {
            "boxes": torch.tensor([[10.0, 10.0, 30.0, 30.0]]),
            "gaze_ignore_boxes": torch.tensor([[40.0, 5.0, 80.0, 25.0]]),
            "gaze_points": torch.tensor([[[50.0, 20.0]]]),
            "img_size": torch.tensor([50.0, 100.0]),
        }

    def test_resize_scales_ignore_boxes(self):
        _, target = gaze_transforms.resize(self.image, self.target, (200, 100))

        torch.testing.assert_close(
            target["gaze_ignore_boxes"],
            torch.tensor([[80.0, 10.0, 160.0, 50.0]]),
        )

    def test_hflip_flips_ignore_boxes(self):
        _, target = gaze_transforms.hflip(self.image, self.target)

        torch.testing.assert_close(
            target["gaze_ignore_boxes"],
            torch.tensor([[20.0, 5.0, 60.0, 25.0]]),
        )

    def test_normalize_converts_ignore_boxes_to_normalized_cxcywh(self):
        image = torch.zeros((3, 50, 100), dtype=torch.float32)
        _, target = gaze_transforms.Normalize([0, 0, 0], [1, 1, 1])(
            image,
            self.target,
        )

        torch.testing.assert_close(
            target["gaze_ignore_boxes"],
            torch.tensor([[0.6, 0.3, 0.4, 0.4]]),
        )


if __name__ == "__main__":
    unittest.main()
