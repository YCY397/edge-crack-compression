import unittest

import torch

from crackseg.models import FEM, IAGM, LightNet, UsB


class ModuleShapeTests(unittest.TestCase):
    def test_fem_preserves_shape(self) -> None:
        module = FEM(channels=32).eval()
        inputs = torch.randn(2, 32, 8, 8)
        with torch.inference_mode():
            outputs = module(inputs)
        self.assertEqual(outputs.shape, inputs.shape)

    def test_upsampling_block_scale(self) -> None:
        module = UsB(32, 32, scale_factor=4).eval()
        inputs = torch.randn(1, 32, 8, 8)
        with torch.inference_mode():
            outputs = module(inputs)
        self.assertEqual(outputs.shape, (1, 32, 32, 32))

    def test_iagm_aligns_gating_and_skip_features(self) -> None:
        module = IAGM(32, 24, 32).eval()
        gating = torch.randn(1, 32, 16, 16)
        skip = torch.randn(1, 24, 16, 16)
        with torch.inference_mode():
            outputs = module(gating, skip)
        self.assertEqual(outputs.shape, (1, 32, 16, 16))

    def test_lightnet_restores_input_resolution(self) -> None:
        model = LightNet().eval()
        inputs = torch.randn(1, 3, 64, 64)
        with torch.inference_mode():
            logits = model(inputs)
        self.assertEqual(logits.shape, (1, 1, 64, 64))
        self.assertTrue(torch.isfinite(logits).all())


if __name__ == "__main__":
    unittest.main()
