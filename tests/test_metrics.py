import unittest

import torch

from crackseg.metrics import class_iou, dice, f1_iou, iou


class BinaryMetricTests(unittest.TestCase):
    def setUp(self) -> None:
        self.targets = torch.tensor(
            [[[0.0, 1.0], [0.0, 1.0]]]
        )

    def test_perfect_prediction(self) -> None:
        self.assertAlmostEqual(float(dice(self.targets, self.targets)), 1.0)
        self.assertAlmostEqual(float(iou(self.targets, self.targets)), 1.0)
        class_scores = class_iou(self.targets, self.targets)
        self.assertTrue(torch.allclose(class_scores, torch.ones(2)))
        self.assertAlmostEqual(float(f1_iou(self.targets, self.targets)), 1.0)

    def test_all_background_prediction(self) -> None:
        predictions = torch.zeros_like(self.targets)
        expected_dice = 0.0
        expected_iou = 0.0
        self.assertAlmostEqual(
            float(dice(predictions, self.targets)),
            expected_dice,
            delta=1e-6,
        )
        self.assertAlmostEqual(
            float(iou(predictions, self.targets)),
            expected_iou,
            delta=1e-6,
        )

    def test_logits_are_supported(self) -> None:
        logits = torch.where(
            self.targets > 0.5,
            torch.tensor(20.0),
            torch.tensor(-20.0),
        )
        self.assertAlmostEqual(
            float(dice(logits, self.targets, from_logits=True)), 1.0
        )

    def test_shape_mismatch_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            dice(torch.zeros(1, 2, 2), torch.zeros(1, 2, 3))


if __name__ == "__main__":
    unittest.main()
