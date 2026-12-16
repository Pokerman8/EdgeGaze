import types
import unittest

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from engine.gaze import dataset as gaze_dataset
from engine.gaze.dataset import PRIOR_CHANNELS, _GazeDatasetMixin, _rasterize_boxes
from engine.gaze.decoder import EdgeGazeTransformer, SceneAttentionField, _add_pixel_logits
from engine.gaze.ecdet_criterion import EdgeGazeECDetCriterion
from engine.gaze.hgttr import transforms as T


def _prior_owner(size=8):
    """Minimal stand-in for a dataset instance, for the mixin's prior helpers."""
    owner = types.SimpleNamespace(
        gaze_heatmap_size=size,
        prior_map_size=size,
        use_priors=True,
        prior_saliency_dir=None,
        prior_object_boxes=None,
        prior_head_boxes=None,
    )
    owner._build_prior_maps = types.MethodType(_GazeDatasetMixin._build_prior_maps, owner)
    owner._attach_priors = types.MethodType(_GazeDatasetMixin._attach_priors, owner)
    return owner


def _raw_target(width, height, box, gaze_xy):
    return {
        "boxes": torch.tensor([box], dtype=torch.float32),
        "gaze_points": torch.tensor([[gaze_xy]], dtype=torch.float32),
        "gaze_points_padding": torch.zeros((1, 1), dtype=torch.bool),
        "img_size": torch.tensor([height, width], dtype=torch.float32),
    }


class RasterizeTest(unittest.TestCase):
    def test_left_half_box_fills_left_cells_only(self):
        boxes = torch.tensor([[0.25, 0.5, 0.5, 1.0]])  # cxcywh: x in [0, 0.5]
        grid = _rasterize_boxes(boxes, 8)
        self.assertEqual(grid.shape, (8, 8))
        self.assertTrue(torch.equal(grid[:, :4], torch.ones(8, 4)))
        self.assertTrue(torch.equal(grid[:, 4:], torch.zeros(8, 4)))

    def test_empty_and_out_of_image_boxes(self):
        self.assertEqual(_rasterize_boxes(torch.zeros((0, 4)), 4).sum().item(), 0)
        outside = torch.tensor([[1.5, 0.5, 0.2, 0.2]])
        self.assertEqual(_rasterize_boxes(outside, 4).sum().item(), 0)
        overlapping = torch.tensor([[0.5, 0.5, 1.0, 1.0], [0.5, 0.5, 0.5, 0.5]])
        self.assertEqual(_rasterize_boxes(overlapping, 4).max().item(), 1.0)


class TransformConsistencyTest(unittest.TestCase):
    def _image_and_target(self):
        width, height = 100, 80
        image = Image.new("RGB", (width, height))
        density = np.zeros((height, width), dtype=np.float32)
        density[10:20, 5:15] = 1.0  # saliency spike near the top-left corner
        density /= density.sum()
        target = _raw_target(width, height, [10, 10, 30, 30], [50, 40])
        target["prior_saliency"] = Image.fromarray(density, mode="F")
        target["prior_object_boxes"] = torch.tensor([[0.0, 0.0, 50.0, 80.0]])  # left half
        target["prior_head_boxes"] = torch.tensor([[10.0, 10.0, 30.0, 30.0]])
        return image, target

    def test_hflip_mirrors_dense_prior_and_prior_boxes(self):
        image, target = self._image_and_target()
        _, flipped = T.hflip(image, target)
        density = np.asarray(flipped["prior_saliency"])
        self.assertGreater(density[10:20, 85:95].sum(), 0.99)
        torch.testing.assert_close(
            flipped["prior_object_boxes"], torch.tensor([[50.0, 0.0, 100.0, 80.0]])
        )
        torch.testing.assert_close(
            flipped["prior_head_boxes"], torch.tensor([[70.0, 10.0, 90.0, 30.0]])
        )

    def test_resize_and_normalize_keep_prior_keys_aligned(self):
        image, target = self._image_and_target()
        resized_image, resized = T.resize(image, target, (64, 64))
        self.assertEqual(resized["prior_saliency"].size, (64, 64))
        self.assertEqual(resized_image.size, (64, 64))
        tensor_image = T.ToTensor()(resized_image, None)[0]
        _, normalized = T.Normalize([0.5] * 3, [0.5] * 3)(tensor_image, resized)
        # object box covered the left half -> normalised cxcywh (0.25, 0.5, 0.5, 1.0)
        torch.testing.assert_close(
            normalized["prior_object_boxes"], torch.tensor([[0.25, 0.5, 0.5, 1.0]])
        )

    def test_build_prior_maps_after_flip(self):
        image, target = self._image_and_target()
        pipeline = T.Compose(
            [
                T.RandomHorizontalFlip(p=1.0),
                T.RandomResize([(64, 64)]),
                T.ToTensor(),
                T.Normalize([0.5] * 3, [0.5] * 3),
            ]
        )
        _, transformed = pipeline(image, target)
        maps, valid = _prior_owner(size=8)._build_prior_maps(transformed)

        self.assertEqual(maps.shape, (len(PRIOR_CHANNELS), 8, 8))
        self.assertTrue(valid.all().item())
        self.assertAlmostEqual(maps[0].sum().item(), 1.0, places=5)
        # saliency spike was top-left -> after the flip it is top-right
        self.assertGreater(maps[0, :3, 5:].sum().item(), 0.9)
        # object box covered the left half -> right half after the flip
        self.assertTrue(torch.equal(maps[1][:, 4:], torch.ones(8, 4)))
        self.assertEqual(maps[1][:, :4].sum().item(), 0.0)
        self.assertGreater(maps[2].sum().item(), 0)
        for key in ("prior_saliency", "prior_object_boxes", "prior_head_boxes"):
            self.assertNotIn(key, transformed)

    def test_missing_saliency_marks_channel_invalid(self):
        owner = _prior_owner(size=4)
        target = {"prior_object_boxes": torch.zeros((0, 4))}
        maps, valid = owner._build_prior_maps(target)
        self.assertEqual(valid.tolist(), [False, True, False])
        self.assertEqual(maps.sum().item(), 0.0)

    def test_attach_priors_scales_object_boxes_and_unions_heads(self):
        owner = _prior_owner()
        owner.prior_object_boxes = {"a.jpg": np.array([[0.1, 0.2, 0.5, 0.6]], dtype=np.float32)}
        owner.prior_head_boxes = {"a.jpg": np.array([[1.0, 2.0, 3.0, 4.0]], dtype=np.float32)}
        target = {"boxes": torch.tensor([[5.0, 6.0, 7.0, 8.0]])}
        owner._attach_priors(target, "a.jpg", Image.new("RGB", (100, 50)))
        torch.testing.assert_close(
            target["prior_object_boxes"], torch.tensor([[10.0, 10.0, 50.0, 30.0]])
        )
        self.assertEqual(target["prior_head_boxes"].shape, (2, 4))
        self.assertNotIn("prior_saliency", target)


class SceneAttentionFieldTest(unittest.TestCase):
    def test_shapes_and_zero_initialised_scene_term(self):
        saf = SceneAttentionField(
            hidden_dim=8,
            query_dims=[8, 8],
            num_channels=3,
            size=4,
            use_field=True,
            use_scene_term=True,
            use_interaction=True,
        )
        state = saf(torch.randn(2, 8, 10, 10))
        self.assertEqual(state["pixels"].shape, (2, 8, 4, 4))
        self.assertEqual(state["field"].shape, (2, 3, 4, 4))
        self.assertEqual(state["scene"].shape, (2, 1, 4, 4))
        self.assertEqual(state["scene"].abs().sum().item(), 0.0)
        interaction = saf.interaction(state["pixels"], torch.randn(2, 5, 8), layer_idx=1)
        self.assertEqual(interaction.shape, (2, 5, 4, 4))

    def test_add_pixel_logits_respects_outside_bin(self):
        logits = torch.zeros(1, 2, 17)
        extra = torch.ones(1, 1, 16)
        out = _add_pixel_logits(logits, extra)
        self.assertEqual(out[..., :16].sum().item(), 32.0)
        self.assertEqual(out[..., 16].sum().item(), 0.0)

    def test_decoder_branch_adds_terms_and_exposes_field(self):
        model = EdgeGazeTransformer(
            num_classes=1,
            hidden_dim=8,
            num_queries=2,
            feat_channels=[8],
            feat_strides=[8],
            num_levels=1,
            num_points=2,
            nhead=2,
            num_layers=2,
            dim_feedforward=16,
            num_denoising=0,
            reg_max=4,
            gaze_heatmap_size=4,
            gaze_dim_feedforward=16,
            gaze_cross_attn_type="none",
            use_saf=True,
            saf_fuse=True,
            use_gaze_interaction=True,
        )
        decoder_queries = torch.randn(2, 1, 2, 8)
        memory = torch.randn(1, 4, 8)
        spatial_feat = torch.randn(1, 8, 6, 6)
        saf_state = model.gaze_saf(spatial_feat)

        _, _, with_saf, _ = model._run_gaze_branch(
            decoder_queries, memory, spatial_feat, saf_state=saf_state
        )
        _, _, without_saf, _ = model._run_gaze_branch(decoder_queries, memory, spatial_feat)
        self.assertEqual(with_saf.shape, (2, 1, 2, 16))
        self.assertFalse(torch.allclose(with_saf, without_saf))
        self.assertIn("field", saf_state)

    def test_saf_rejects_dense_head(self):
        with self.assertRaises(ValueError):
            EdgeGazeTransformer(
                num_classes=1,
                hidden_dim=8,
                num_queries=2,
                feat_channels=[8],
                feat_strides=[8],
                num_levels=1,
                num_points=2,
                nhead=2,
                num_layers=2,
                dim_feedforward=16,
                num_denoising=0,
                reg_max=4,
                gaze_heatmap_size=4,
                gaze_cross_attn_type="none",
                use_dense_gaze_heatmap_head=True,
                use_saf=True,
            )


class SafLossTest(unittest.TestCase):
    def _stub(self, weights=(1.0, 1.0, 1.0), dice=1.0):
        return types.SimpleNamespace(saf_loss_weights=weights, saf_dice_weight=dice)

    def _targets(self):
        maps = torch.zeros(3, 4, 4)
        maps[0] = torch.softmax(torch.randn(16), dim=0).view(4, 4)
        maps[1, :, :2] = 1.0
        maps[2, 0, 0] = 1.0
        return [{"prior_maps": maps, "prior_maps_valid": torch.tensor([True, True, True])}]

    def test_saliency_kl_is_zero_for_matching_distribution(self):
        targets = self._targets()
        logits = torch.zeros(1, 3, 4, 4)
        logits[0, 0] = torch.log(targets[0]["prior_maps"][0])
        logits[0, 1] = torch.where(targets[0]["prior_maps"][1] > 0, 20.0, -20.0)
        losses = EdgeGazeECDetCriterion._compute_saf_loss_group(
            self._stub(), {"pred_saf_logits": logits}, targets
        )
        self.assertEqual(set(losses), {"loss_saf_saliency", "loss_saf_objects", "loss_saf_heads"})
        self.assertLess(losses["loss_saf_saliency"].item(), 1e-5)
        self.assertLess(losses["loss_saf_objects"].item(), 0.2)
        self.assertGreater(losses["loss_saf_heads"].item(), 0.5)

    def test_zero_weights_or_missing_priors_skip(self):
        targets = self._targets()
        logits = torch.randn(1, 3, 4, 4)
        self.assertEqual(
            EdgeGazeECDetCriterion._compute_saf_loss_group(
                self._stub(weights=(0, 0, 0)), {"pred_saf_logits": logits}, targets
            ),
            {},
        )
        self.assertEqual(
            EdgeGazeECDetCriterion._compute_saf_loss_group(
                self._stub(), {"pred_saf_logits": logits}, [{"boxes": torch.zeros(0, 4)}]
            ),
            {},
        )

    def test_invalid_channel_contributes_zero_but_keeps_key(self):
        targets = self._targets()
        targets[0]["prior_maps_valid"] = torch.tensor([False, True, True])
        losses = EdgeGazeECDetCriterion._compute_saf_loss_group(
            self._stub(), {"pred_saf_logits": torch.randn(1, 3, 4, 4, requires_grad=True)}, targets
        )
        self.assertEqual(losses["loss_saf_saliency"].item(), 0.0)
        self.assertTrue(losses["loss_saf_saliency"].requires_grad)


if __name__ == "__main__":
    unittest.main()
