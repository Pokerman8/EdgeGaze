import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

from engine.core import YAMLConfig
from engine.gaze.checkpoint import (
    checkpoint_sha256,
    prepare_ecdet_transfer_state,
)
from engine.solver import GazeSolver


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT_PATH = Path(os.environ.get(
    "EDGEGAZE_DETECTOR", PROJECT_ROOT / "weights" / "pretrained" / "ecdet" / "ecdet_m_o3652coco.pth"
))
CONFIG_PATH = PROJECT_ROOT / "configs" / "models" / "edgegaze_m.yaml"
EXPECTED_SHA256 = (
    "e134552c75fa1bec850cb3f95eded64eac8c015abbfe14d5dd6ae141e6da66b2"
)


def _toy_states():
    current = {
        "backbone.backbone.weight": torch.zeros(2, 2),
        "backbone.projector.weight": torch.zeros(2, 2),
        "encoder.weight": torch.zeros(2, 2),
        "decoder.decoder.weight": torch.zeros(2, 2),
        "decoder.enc_bbox_head.weight": torch.zeros(4, 2),
        "decoder.enc_score_head.weight": torch.zeros(1, 2),
        "decoder.enc_score_head.bias": torch.zeros(1),
        "decoder.dec_score_head.0.weight": torch.zeros(1, 2),
        "decoder.dec_score_head.0.bias": torch.zeros(1),
        "decoder.denoising_class_embed.weight": torch.zeros(2, 2),
        "decoder.anchors": torch.zeros(1, 4),
        "decoder.valid_mask": torch.ones(1, 1),
        "decoder.gaze_blocks.0.weight": torch.zeros(2, 2),
    }
    checkpoint = {
        "backbone.backbone.weight": torch.ones(2, 2),
        "backbone.projector.weight": torch.ones(2, 2),
        "encoder.weight": torch.ones(2, 2),
        "decoder.decoder.weight": torch.ones(2, 2),
        "decoder.enc_bbox_head.weight": torch.ones(4, 2),
        "decoder.enc_score_head.weight": torch.ones(80, 2),
        "decoder.enc_score_head.bias": torch.ones(80),
        "decoder.dec_score_head.0.weight": torch.ones(80, 2),
        "decoder.dec_score_head.0.bias": torch.ones(80),
        "decoder.denoising_class_embed.weight": torch.ones(81, 2),
        "decoder.anchors": torch.ones(1, 4),
        "decoder.valid_mask": torch.zeros(1, 1),
    }
    return current, checkpoint


class ECDetTransferStateTest(unittest.TestCase):
    def test_only_reusable_detection_state_is_selected(self):
        current, checkpoint = _toy_states()

        transfer, report = prepare_ecdet_transfer_state(current, checkpoint)

        self.assertEqual(
            set(transfer),
            {
                "backbone.backbone.weight",
                "backbone.projector.weight",
                "encoder.weight",
                "decoder.decoder.weight",
                "decoder.enc_bbox_head.weight",
            },
        )
        self.assertEqual(report["reset_score_dn_count"], 5)
        self.assertEqual(report["regenerated_buffer_count"], 2)
        self.assertEqual(report["new_gaze_tensor_count"], 1)

    def test_unapproved_shape_mismatch_fails(self):
        current, checkpoint = _toy_states()
        checkpoint["encoder.weight"] = torch.ones(3, 2)

        with self.assertRaisesRegex(RuntimeError, "shape mismatches"):
            prepare_ecdet_transfer_state(current, checkpoint)

    def test_unknown_checkpoint_key_fails(self):
        current, checkpoint = _toy_states()
        checkpoint["unknown.weight"] = torch.ones(1)

        with self.assertRaisesRegex(RuntimeError, "unexpected checkpoint keys"):
            prepare_ecdet_transfer_state(current, checkpoint)

    def test_checkpoint_denoising_key_is_ignored_when_denoising_is_disabled(self):
        current, checkpoint = _toy_states()
        current.pop("decoder.denoising_class_embed.weight")

        transfer, report = prepare_ecdet_transfer_state(current, checkpoint)

        self.assertNotIn("decoder.denoising_class_embed.weight", transfer)
        self.assertEqual(report["reset_score_dn_count"], 4)

    def test_checkpoint_gaze_state_fails(self):
        current, checkpoint = _toy_states()
        checkpoint["decoder.gaze_blocks.0.weight"] = torch.ones(2, 2)

        with self.assertRaisesRegex(RuntimeError, "checkpoint contains gaze keys"):
            prepare_ecdet_transfer_state(current, checkpoint)

    def test_sha256_is_stable(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "checkpoint.bin"
            path.write_bytes(b"ecdet")

            self.assertEqual(
                checkpoint_sha256(path),
                "59d36a47595b695879de8a69bf9e13a18a405d67484a365353ebd88d17ebfa32",
            )

    def test_policy_requires_exactly_one_initialization_source(self):
        solver = object.__new__(GazeSolver)
        solver.cfg = SimpleNamespace(
            yaml_cfg={"tuning_policy": "ecdet_to_edgegaze"},
            tuning="pretrain.pth",
            resume="resume.pth",
        )

        with self.assertRaisesRegex(ValueError, "mutually exclusive"):
            solver._setup()

        solver.cfg.tuning = None
        solver.cfg.resume = None
        with self.assertRaisesRegex(ValueError, "requires --tuning"):
            solver._setup()

    def test_policy_requires_expected_checkpoint_hash(self):
        solver = object.__new__(GazeSolver)
        solver.cfg = SimpleNamespace(
            yaml_cfg={"tuning_policy": "ecdet_to_edgegaze"},
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "checkpoint.pth"
            path.write_bytes(b"checkpoint")

            with self.assertRaisesRegex(ValueError, "tuning_expected_sha256"):
                solver.load_tuning_state(str(path))


@unittest.skipUnless(CHECKPOINT_PATH.is_file(), "ECDet checkpoint is unavailable")
class ECDetTransferIntegrationTest(unittest.TestCase):
    def test_real_checkpoint_matches_the_declared_transfer_contract(self):
        config = YAMLConfig(str(CONFIG_PATH), task="gaze")
        self.assertTrue(config.yaml_cfg["ViTAdapter"]["skip_load_backbone"])
        self.assertIsNone(config.yaml_cfg["ViTAdapter"]["weights_path"])
        self.assertEqual(
            config.yaml_cfg["tuning_expected_sha256"],
            EXPECTED_SHA256,
        )
        self.assertEqual(checkpoint_sha256(CHECKPOINT_PATH), EXPECTED_SHA256)

        model = config.model
        current_state = model.state_dict()
        checkpoint_state = torch.load(
            CHECKPOINT_PATH,
            map_location="cpu",
            weights_only=True,
        )["model"]
        transfer, report = prepare_ecdet_transfer_state(
            current_state,
            checkpoint_state,
        )

        self.assertEqual(report["checkpoint_tensor_count"], 667)
        self.assertEqual(report["current_tensor_count"], 742)
        self.assertEqual(report["loaded_tensor_count"], 654)
        self.assertEqual(report["loaded_numel"], 19327482)
        self.assertEqual(report["reset_score_dn_count"], 11)
        self.assertEqual(report["regenerated_buffer_count"], 2)
        self.assertEqual(report["new_gaze_tensor_count"], 75)
        self.assertEqual(
            report["loaded_groups"],
            {
                "backbone": 166,
                "decoder": 146,
                "encoder": 336,
                "projector": 6,
            },
        )

        untouched_keys = (
            report["reset_score_dn_keys"]
            + report["regenerated_buffer_keys"]
            + report["new_gaze_keys"]
        )
        untouched_before = {
            key: current_state[key].clone() for key in untouched_keys
        }
        incompatible = model.load_state_dict(transfer, strict=False)

        self.assertEqual(set(incompatible.missing_keys), set(untouched_keys))
        self.assertEqual(incompatible.unexpected_keys, [])
        loaded_state = model.state_dict()
        for key, checkpoint_tensor in transfer.items():
            self.assertTrue(torch.equal(loaded_state[key], checkpoint_tensor), key)
        for key, initial_tensor in untouched_before.items():
            self.assertTrue(torch.equal(loaded_state[key], initial_tensor), key)


if __name__ == "__main__":
    unittest.main()
