import unittest

import torch

from lib.evaluation import compute_error


class MeanAbsolutePercentageErrorTest(unittest.TestCase):
    def test_signed_zero_and_missing_targets(self):
        # The last target is unobserved. The zero target is excluded from MAPE.
        targets = torch.tensor([[[-2.0], [0.0], [4.0], [-4.0]]])
        predictions = torch.tensor([[[-1.0], [100.0], [3.0], [12.0]]])
        mask = torch.tensor([[[1.0], [1.0], [1.0], [0.0]]])
        norm = {"data_min": torch.tensor([-4.0]), "data_max": torch.tensor([4.0])}

        for truth, pred, rescale in (
            (targets, predictions, None),
            ((targets + 4) / 8, (predictions + 4) / 8, norm),
        ):
            with self.subTest(rescale=rescale is not None):
                total, count = compute_error(truth, pred, mask, "MAPE", "sum", rescale)
                self.assertEqual(count.item(), 2)
                self.assertAlmostEqual(total.item(), 1 / 2 + 1 / 4)
                mean = compute_error(truth, pred, mask, "MAPE", "mean", rescale)
                self.assertAlmostEqual(mean.item(), 0.375)
