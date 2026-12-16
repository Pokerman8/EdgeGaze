import unittest

import torch
import torch.nn.functional as F

from engine.gaze.decoder import EdgeGazeTransformer, unified_gaze_field_outputs
from engine.gaze.ecdet_criterion import EdgeGazeECDetCriterion
from engine.gaze.hgttr.criteria.losses.GazeHeatmapLoss import GazeHeatmapLoss
from engine.gaze.match_utils import get_target_mask


def _unified_model(**kwargs):
    model_kwargs = dict(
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
        use_unified_gaze_field=True,
    )
    model_kwargs.update(kwargs)
    return EdgeGazeTransformer(**model_kwargs)


class UnifiedFieldOutputsTest(unittest.TestCase):
    def test_pixel_probs_and_log_odds_match_field_softmax(self):
        logits = torch.randn(2, 3, 17)

        pixel_probs, log_odds = unified_gaze_field_outputs(logits)
        field = F.softmax(logits, dim=-1)

        torch.testing.assert_close(pixel_probs, field[..., :-1])
        torch.testing.assert_close(
            log_odds.sigmoid(),
            field[..., -1:],
            atol=1e-6,
            rtol=1e-6,
        )


class CombinedMaskTest(unittest.TestCase):
    def test_get_target_mask_accepts_key_tuple(self):
        target = {
            "boxes": torch.zeros(3, 4),
            "has_gaze_gt": torch.tensor([True, False, False]),
            "has_outside_gt": torch.tensor([False, True, False]),
        }

        mask = get_target_mask(target, ("has_gaze_gt", "has_outside_gt"))

        self.assertEqual(mask.tolist(), [True, True, False])


class UnifiedGazeHeatmapLossTest(unittest.TestCase):
    def _loss(self, **kwargs):
        loss_kwargs = dict(
            loss_weight=1,
            gaze_heatmap_size=2,
            loss_type="softmax_kl",
        )
        loss_kwargs.update(kwargs)
        return GazeHeatmapLoss(**loss_kwargs)

    def test_outside_bin_rejects_mse(self):
        with self.assertRaises(ValueError):
            self._loss(outside_bin=True, loss_type="mse")

    def test_outside_instance_targets_outside_bin(self):
        loss_fn = self._loss(outside_bin=True)
        logits = torch.randn(1, 1, 5, requires_grad=True)
        outputs = {
            "pred_gaze_heatmap": logits.softmax(dim=-1)[..., :-1],
            "pred_gaze_heatmap_logits": logits,
        }
        # Dataset fills watch-outside heatmaps with a constant value.
        target = {
            "gaze_watch_outside": torch.tensor([[1]]),
            "gaze_heatmaps": torch.ones(1, 2, 2),
        }
        indices = [(torch.tensor([0]), torch.tensor([0]))]

        loss = loss_fn(
            outputs,
            [target],
            indices,
            src_permutation_idx=(torch.tensor([0]), torch.tensor([0])),
            num_boxes=1,
        )
        expected = -F.log_softmax(logits, dim=-1)[0, 0, -1]

        torch.testing.assert_close(loss, expected)
        loss.backward()
        # Gradient must push the outside logit up (p_out - 1 < 0).
        self.assertLess(logits.grad[0, 0, -1].item(), 0.0)

    def test_in_frame_instance_pushes_outside_mass_down(self):
        loss_fn = self._loss(outside_bin=True)
        logits = torch.randn(1, 1, 5, requires_grad=True)
        outputs = {"pred_gaze_heatmap_logits": logits}
        heatmap = torch.zeros(1, 2, 2)
        heatmap[0, 0, 0] = 1.0
        target = {
            "gaze_watch_outside": torch.tensor([[0]]),
            "gaze_heatmaps": heatmap,
        }
        indices = [(torch.tensor([0]), torch.tensor([0]))]

        loss = loss_fn(
            outputs,
            [target],
            indices,
            src_permutation_idx=(torch.tensor([0]), torch.tensor([0])),
            num_boxes=1,
        )
        expected = -F.log_softmax(logits, dim=-1)[0, 0, 0]

        torch.testing.assert_close(loss, expected)
        loss.backward()
        # Gradient on the outside bin equals P(outside) > 0 (pushes it down).
        self.assertGreater(logits.grad[0, 0, -1].item(), 0.0)


class UnifiedDecoderTest(unittest.TestCase):
    def test_unified_branch_outputs_field_quantities(self):
        model = _unified_model()
        decoder_queries = torch.randn(2, 1, 2, 8)
        memory = torch.randn(1, 4, 8)

        watch_outside, heatmap, heatmap_logits, _ = model._run_gaze_branch(
            decoder_queries,
            memory,
        )

        self.assertFalse(hasattr(model, "gaze_watch_outside_embed"))
        self.assertEqual(watch_outside.shape, (2, 1, 2, 1))
        self.assertEqual(heatmap.shape, (2, 1, 2, 16))
        self.assertEqual(heatmap_logits.shape, (2, 1, 2, 17))
        field = F.softmax(heatmap_logits, dim=-1)
        torch.testing.assert_close(heatmap, field[..., :-1])
        torch.testing.assert_close(
            watch_outside.sigmoid(),
            field[..., -1:],
            atol=1e-6,
            rtol=1e-6,
        )

    def test_unified_field_rejects_non_mlp_heads(self):
        with self.assertRaises(ValueError):
            _unified_model(use_dense_gaze_heatmap_head=True)
        with self.assertRaises(ValueError):
            _unified_model(gaze_cross_attn_type="single_scale_dot_product")


class UnifiedCriterionTest(unittest.TestCase):
    class _FixedMatcher:
        mask_point_sample_ratio = None

        def __call__(self, outputs, targets):
            return {
                "indices": [
                    (torch.tensor([0, 1, 2]), torch.tensor([0, 1, 2])),
                ]
            }

    def _criterion(self, **kwargs):
        return EdgeGazeECDetCriterion(
            matcher=self._FixedMatcher(),
            weight_dict={},
            losses=[],
            num_classes=1,
            gaze_heatmap_size=2,
            loss_gaze_heatmap_weight=1,
            loss_gaze_heatmap_type="softmax_kl",
            **kwargs,
        )

    def test_unified_mode_allows_gaze_dn_heatmap(self):
        # The DN heatmap branch shares the 4097-way head, so it can be trained
        # against the same unified target.
        criterion = self._criterion(
            use_unified_gaze_field=True,
            loss_gaze_dn_heatmap_weight=1.0,
        )
        self.assertEqual(criterion.loss_gaze_dn_heatmap_weight, 1.0)
        self.assertTrue(criterion.gaze_heatmap_loss.outside_bin)

    def test_unified_mode_rejects_gaze_dn_coord(self):
        # compute_coord_loss contracts the softmax with a [S*S, 2] grid, which
        # the extra outside bin does not fit.
        with self.assertRaises(ValueError):
            self._criterion(
                use_unified_gaze_field=True,
                loss_gaze_dn_coord_weight=1.0,
            )

    def test_unified_mode_rejects_gaze_dn_watch_outside(self):
        # The outside log-odds are a deterministic function of the unified
        # logits, so a separate BCE would supervise them twice.
        with self.assertRaises(ValueError):
            self._criterion(
                use_unified_gaze_field=True,
                loss_gaze_dn_watch_outside_weight=1.0,
            )

    def test_unified_mode_supervises_all_annotated_instances(self):
        criterion = self._criterion(use_unified_gaze_field=True)
        logits = torch.randn(1, 3, 5)
        outputs = {
            "pred_logits": torch.zeros(1, 3, 1),
            "pred_gaze_heatmap": logits.softmax(dim=-1)[..., :-1],
            "pred_gaze_heatmap_logits": logits,
            "pred_gaze_watch_outside": torch.zeros(1, 3, 1),
        }
        in_frame_heatmap = torch.zeros(2, 2)
        in_frame_heatmap[0, 0] = 1.0
        # Instance 0: in-frame GT, instance 1: watch-outside GT, instance 2: aux.
        target = {
            "boxes": torch.zeros(3, 4),
            "has_gaze_gt": torch.tensor([True, False, False]),
            "has_outside_gt": torch.tensor([False, True, False]),
            "gaze_watch_outside": torch.tensor([[0], [1], [0]]),
            "gaze_heatmaps": torch.stack(
                [in_frame_heatmap, torch.ones(2, 2), torch.zeros(2, 2)]
            ),
        }

        losses = criterion._compute_gaze_loss_group(outputs, [target])

        self.assertIn("loss_gaze_heatmap", losses)
        self.assertNotIn("loss_gaze_watch_outside", losses)
        log_probs = F.log_softmax(logits, dim=-1)
        expected = (-log_probs[0, 0, 0] - log_probs[0, 1, -1]) / 2
        torch.testing.assert_close(losses["loss_gaze_heatmap"], expected)

    def test_unified_dn_heatmap_supervises_in_frame_and_outside(self):
        """The DN branch must build the same 4097-way target as the main branch:
        in-frame slots on the pixel bins, watch-outside slots on the outside bin."""
        criterion = self._criterion(
            use_unified_gaze_field=True,
            loss_gaze_dn_heatmap_weight=1.0,
        )
        logits = torch.randn(1, 3, 5)
        dn_outputs = {
            "pred_gaze_heatmap": logits.softmax(dim=-1)[..., :-1],
            "pred_gaze_heatmap_logits": logits,
            "pred_gaze_watch_outside": torch.zeros(1, 3, 1),
            # DN slot i is assigned to target index target_indices[0][i].
            "target_indices": torch.tensor([[0, 1, 2]]),
            "valid_mask": torch.tensor([[True, True, True]]),
        }
        in_frame_heatmap = torch.zeros(2, 2)
        in_frame_heatmap[0, 0] = 1.0
        target = {
            "boxes": torch.zeros(3, 4),
            "has_gaze_gt": torch.tensor([True, False, False]),
            "has_outside_gt": torch.tensor([False, True, False]),
            "gaze_watch_outside": torch.tensor([[0], [1], [0]]),
            "gaze_heatmaps": torch.stack(
                [in_frame_heatmap, torch.ones(2, 2), torch.zeros(2, 2)]
            ),
        }

        losses = criterion._compute_gaze_dn_loss_group(dn_outputs, [target])

        self.assertIn("loss_gaze_dn_heatmap", losses)
        self.assertNotIn("loss_gaze_dn_watch_outside", losses)
        log_probs = F.log_softmax(logits, dim=-1)
        # Slot 0 targets pixel bin 0, slot 1 targets the outside bin, slot 2 is
        # an aux head and contributes nothing; the mean runs over both rows.
        expected = (-log_probs[0, 0, 0] - log_probs[0, 1, -1]) / 2
        torch.testing.assert_close(losses["loss_gaze_dn_heatmap"], expected)

    def test_non_unified_dn_heatmap_skips_outside_rows(self):
        """Without the unified field the DN branch keeps its old behaviour:
        watch-outside rows carry no heatmap target and are dropped."""
        criterion = self._criterion(
            use_unified_gaze_field=False,
            loss_gaze_dn_heatmap_weight=1.0,
        )
        logits = torch.randn(1, 2, 4)
        dn_outputs = {
            "pred_gaze_heatmap": logits.softmax(dim=-1),
            "pred_gaze_heatmap_logits": logits,
            "pred_gaze_watch_outside": torch.zeros(1, 2, 1),
            "target_indices": torch.tensor([[0, 1]]),
            "valid_mask": torch.tensor([[True, True]]),
        }
        in_frame_heatmap = torch.zeros(2, 2)
        in_frame_heatmap[0, 0] = 1.0
        target = {
            "boxes": torch.zeros(2, 4),
            "has_gaze_gt": torch.tensor([True, False]),
            "has_outside_gt": torch.tensor([True, True]),
            "gaze_watch_outside": torch.tensor([[0], [1]]),
            "gaze_heatmaps": torch.stack([in_frame_heatmap, torch.zeros(2, 2)]),
        }

        losses = criterion._compute_gaze_dn_loss_group(dn_outputs, [target])

        log_probs = F.log_softmax(logits, dim=-1)
        # Only the in-frame slot contributes, so the mean is over one row.
        torch.testing.assert_close(
            losses["loss_gaze_dn_heatmap"], -log_probs[0, 0, 0]
        )


if __name__ == "__main__":
    unittest.main()
