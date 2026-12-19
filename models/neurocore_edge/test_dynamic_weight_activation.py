import unittest
from dynamic_weight_activation import preview_prompt_activation


class DynamicWeightActivationTests(unittest.TestCase):
    def test_empty_prefix_is_base_only(self):
        plan = preview_prompt_activation("")
        self.assertEqual(plan["phase"], "empty_prefix")
        self.assertEqual(plan["activation_level"], "base_only")
        self.assertTrue(plan["base_dense_backbone_always_active"])

    def test_live_prefix_routes_hindi_math(self):
        plan = preview_prompt_activation("गणित में यह समीकरण कैसे")
        self.assertIn("math", plan["domains"])
        self.assertEqual(plan["phase"], "typing_prefix")

    def test_deep_logic_prompt_selects_only_eligible_adapter(self):
        catalog = {
            "logic-light": {"domains": ["logic"], "min_complexity": "simple"},
            "logic-deep": {"domains": ["logic"], "min_complexity": "deep"},
            "chemistry": {"domains": ["science"], "min_complexity": "standard"},
        }
        plan = preview_prompt_activation(
            "इस तर्क का चरणबद्ध प्रमाण दीजिए और विरोधाभास जाँचें",
            available_adapters=catalog,
        )
        self.assertEqual(plan["complexity"], "deep")
        self.assertIn("logic-light", plan["selected_adapter_ids"])
        self.assertIn("logic-deep", plan["selected_adapter_ids"])
        self.assertNotIn("chemistry", plan["selected_adapter_ids"])

    def test_task_hint_routes_even_short_prompt(self):
        plan = preview_prompt_activation("समीकरण", task="math_reasoning")
        self.assertIn("math", plan["domains"])

    def test_preview_never_claims_weights_loaded_or_modified(self):
        plan = preview_prompt_activation("Explain photosynthesis")
        self.assertTrue(plan["preview_only"])
        self.assertTrue(plan["no_weights_loaded_or_modified"])
        self.assertEqual(plan["selected_adapter_ids"], [])

    def test_available_adapter_is_selected_by_domain(self):
        catalog = {
            "science-r2": {
                "domains": ["science"],
                "min_complexity": "standard",
            }
        }
        plan = preview_prompt_activation(
            "प्रकाश संश्लेषण की प्रक्रिया विस्तार से समझाइए",
            available_adapters=catalog,
        )
        self.assertIn("science-r2", plan["selected_adapter_ids"])
        self.assertEqual(plan["activation_level"], "base_plus_adapter")


if __name__ == "__main__":
    unittest.main()
