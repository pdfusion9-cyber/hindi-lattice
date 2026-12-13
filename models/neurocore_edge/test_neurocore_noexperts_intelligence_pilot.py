import types
import unittest

import torch
from torch import nn

from dhir2b_neurocore import DEFAULT_MODEL_ID
from neurocore_noexperts_intelligence_pilot import (
    BENCHMARK_CASES,
    MODEL_REVISION,
    run_paired_benchmark,
)


class FakeBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = types.SimpleNamespace(max_position_embeddings=16384)
        self.weight = nn.Parameter(torch.zeros(1), requires_grad=False)
        self.calls = []

    def generate(self, input_ids, max_new_tokens, do_sample=False, **kwargs):
        self.calls.append({
            "path": "direct_backbone",
            "max_new_tokens": max_new_tokens,
            "do_sample": do_sample,
            "max_time": kwargs.get("max_time"),
        })
        return torch.cat((input_ids, torch.tensor([[901, 902]])), dim=1)


class FakeModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = FakeBackbone()
        self.base_model_id = DEFAULT_MODEL_ID
        self.base_revision = MODEL_REVISION
        self.num_decoder_layers = 28
        self.hidden_size = 2048
        self.vocab_size = 131072

    def generate_base(self, **kwargs):
        return self.backbone.generate(**kwargs)

    def generate(self, **kwargs):
        raise AssertionError("the no-Experts benchmark must use generate_base")


class FakeTokenizer:
    def __init__(self):
        self.system_prompt_enabled = False

    def encode_chat_with_metadata(self, text, **kwargs):
        self.system_prompt_enabled = bool(kwargs.get("system_prompt"))
        suffix = 3 if self.system_prompt_enabled else 4
        return {
            "encoding": {"input_ids": torch.tensor([[1, 2, suffix]])},
            "text_metadata": {"dominant_script": "deva" if kwargs.get("language_tag") == "hi" else "latn"},
            "control_metadata": {"suggested_expert_id": None},
            "chat_template_applied": True,
            "system_prompt_transport": "native_system_role" if self.system_prompt_enabled else "none",
        }

    def decode(self, ids, **kwargs):
        return "संविधान सहित उत्तर" if self.system_prompt_enabled else "बिना संविधान उत्तर"


class NoExpertsPilotTests(unittest.TestCase):
    def test_paired_benchmark_uses_direct_base_path_only(self):
        model, tokenizer = FakeModel(), FakeTokenizer()
        report, review, key = run_paired_benchmark(
            model, tokenizer, max_time_seconds=2, blind_seed=7
        )
        self.assertEqual(report["status"], "COMPLETED_UNTRAINED_NOEXPERTS_PAIRED_PILOT")
        self.assertFalse(report["experts_enabled"])
        self.assertFalse(report["router_enabled"])
        self.assertFalse(report["training_performed"])
        self.assertFalse(report["weights_modified"])
        self.assertEqual(report["generations"], 12)
        self.assertEqual(len(model.backbone.calls), 12)
        self.assertTrue(all(x["path"] == "direct_backbone" for x in model.backbone.calls))
        self.assertEqual(len(report["results"]), len(BENCHMARK_CASES))
        self.assertEqual(len(review["cases"]), len(BENCHMARK_CASES))
        self.assertEqual(len(key["cases"]), len(BENCHMARK_CASES))
        for row in report["results"]:
            self.assertIn(row["response_A"], ("संविधान सहित उत्तर", "बिना संविधान उत्तर"))
            self.assertIn(row["response_B"], ("संविधान सहित उत्तर", "बिना संविधान उत्तर"))
            self.assertNotEqual(row["response_A"], row["response_B"])
            self.assertIsNone(row["automatic_quality_score"])
            self.assertNotIn("human_constitution_enabled", row)
        for row in key["cases"]:
            self.assertNotEqual(
                row["response_A_human_constitution_enabled"],
                row["response_B_human_constitution_enabled"],
            )

    def test_blind_mapping_is_reproducible_with_seed(self):
        first = run_paired_benchmark(FakeModel(), FakeTokenizer(), max_time_seconds=2, blind_seed=13)
        second = run_paired_benchmark(FakeModel(), FakeTokenizer(), max_time_seconds=2, blind_seed=13)
        # Wall-clock timings and throughput are observations, not part of the
        # seeded blind assignment. They naturally vary between invocations.
        volatile_metrics = {"elapsed_seconds", "tokens_per_second"}

        def stable_rows(report):
            rows = []
            for source in report["results"]:
                row = dict(source)
                for metadata_key in ("metadata_A", "metadata_B"):
                    metadata = dict(row[metadata_key])
                    for metric in volatile_metrics:
                        metadata.pop(metric, None)
                    row[metadata_key] = metadata
                rows.append(row)
            return rows

        self.assertEqual(stable_rows(first[0]), stable_rows(second[0]))
        self.assertEqual(first[1], second[1])
        self.assertEqual(first[2], second[2])

    def test_invalid_time_ceiling_rejected(self):
        with self.assertRaisesRegex(ValueError, "between 1 and 300"):
            run_paired_benchmark(FakeModel(), FakeTokenizer(), max_time_seconds=0.5, blind_seed=1)

    def test_unpinned_checkpoint_rejected(self):
        model = FakeModel()
        model.base_revision = "0" * 40
        with self.assertRaisesRegex(ValueError, "pinned immutable"):
            run_paired_benchmark(model, FakeTokenizer(), blind_seed=1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
