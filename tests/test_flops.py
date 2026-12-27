import unittest

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from engine.edgecrafter.ecvit import Attention
from profile_flops import count_flops, profile_model


class FlopTests(unittest.TestCase):
    def test_attention_counts_both_matrix_products_and_restores_backend(self):
        batch, tokens, width = 1, 17, 32
        layer = Attention(width, num_heads=2, qkv_bias=True).eval()
        x = torch.randn(batch, tokens, width)
        projections = 8 * batch * tokens * width**2  # Q, K, V and output
        attention = 4 * batch * tokens**2 * width  # QK^T and attention weights times V
        with sdpa_kernel([SDPBackend.FLASH_ATTENTION]):
            self.assertEqual(count_flops(layer, x), projections + attention)
            self.assertFalse(torch.backends.cuda.math_sdp_enabled())

    @unittest.skipUnless(torch.__version__.split("+")[0] == "2.8.0",
                         "The reference counts use the PyTorch 2.8.0 operator registry")
    def test_deployed_model_zoo(self):
        expected = {
            "edgegaze_n": (8_524_270, 26_658_622_592),
            "edgegaze_s": (16_189_468, 48_268_661_760),
            "edgegaze_m": (26_584_428, 81_796_551_168),
        }
        for name, counts in expected.items():
            with self.subTest(model=name):
                result = profile_model(name)
                self.assertEqual((result["parameters"], result["flops"]), counts)
