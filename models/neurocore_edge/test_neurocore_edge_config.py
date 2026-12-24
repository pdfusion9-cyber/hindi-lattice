import unittest

from neurocore_edge_config import NeuroCoreEdgeConfig


class NeuroCoreEdgeConfigTests(unittest.TestCase):
    def test_canonical_default_dimensions(self):
        cfg = NeuroCoreEdgeConfig()
        self.assertEqual(cfg.vocab_size, 65536)
        self.assertEqual(cfg.hidden_size, 2048)
        self.assertEqual(cfg.num_hidden_layers, 24)
        self.assertEqual(cfg.num_experts, 20)
        self.assertEqual(cfg.experts_per_token, 2)
        self.assertEqual(cfg.expert_intermediate_size, 2899)
        self.assertEqual(cfg.prelude_layers + cfg.core_unique_layers + cfg.coda_layers, 8)

    def test_invalid_sandwich_depth_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "effective sandwich depth"):
            NeuroCoreEdgeConfig(num_hidden_layers=23)


if __name__ == "__main__":
    unittest.main()
