import unittest

import torch

from paired_logit_distribution_audit import compare_distributions


class LogitDistributionAuditTests(unittest.TestCase):
    def test_identical_distributions_have_zero_js_and_full_overlap(self):
        lp = torch.log_softmax(torch.tensor([3.0, 2.0, 1.0, 0.0]), dim=-1)
        result = compare_distributions(lp, lp.clone(), top_k=3)
        self.assertTrue(result["top1_agreement"])
        self.assertAlmostEqual(result["top10_overlap_fraction"], 1.0)
        self.assertAlmostEqual(result["jensen_shannon_nats"], 0.0, places=7)
        self.assertAlmostEqual(result["kl_base_to_pilot_nats"], 0.0, places=7)

    def test_shifted_distribution_has_positive_js(self):
        p = torch.log_softmax(torch.tensor([5.0, 1.0, 0.0]), dim=-1)
        q = torch.log_softmax(torch.tensor([0.0, 1.0, 5.0]), dim=-1)
        result = compare_distributions(p, q, top_k=2)
        self.assertFalse(result["top1_agreement"])
        self.assertGreater(result["jensen_shannon_nats"], 0.0)
        self.assertGreaterEqual(result["kl_base_to_pilot_nats"], 0.0)

    def test_mismatched_vocab_dimensions_rejected(self):
        with self.assertRaises(ValueError):
            compare_distributions(torch.zeros(3), torch.zeros(4))


if __name__ == "__main__":
    unittest.main()
