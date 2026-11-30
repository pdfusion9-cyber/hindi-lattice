import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import torch

from evaluate_dhir2b_expert import (
    ARCHITECTURE_VERSION,
    EXPERT_ID,
    MODEL_ID,
    MODEL_REVISION,
    TRAIN_SHA256,
    completion_loss,
    evaluate,
    load_trained_expert,
    assert_independent_test_disjoint,
    validate_independent_test_approval,
)


class HeldoutEvaluatorTests(unittest.TestCase):
    def test_completion_loss_ignores_prompt_and_counts_only_assistant_targets(self):
        # Two next-token positions: first masked as prompt, second supervised.
        logits = torch.tensor([[
            [0.0, 5.0, 0.0],
            [0.0, 0.0, 5.0],
            [5.0, 0.0, 0.0],
        ]])
        labels = torch.tensor([[-100, -100, 2]])
        loss, count = completion_loss(logits, labels)
        self.assertEqual(count, 1)
        self.assertLess(loss, 0.02)

    def test_completion_loss_rejects_empty_assistant_targets(self):
        logits = torch.zeros((1, 3, 8))
        labels = torch.tensor([[-100, -100, -100]])
        with self.assertRaisesRegex(ValueError, "no supervised"):
            completion_loss(logits, labels)

    def test_completion_loss_rejects_shape_mismatch(self):
        with self.assertRaisesRegex(ValueError, "dimensions"):
            completion_loss(torch.zeros((1, 3, 8)), torch.zeros((1, 2), dtype=torch.long))

    def test_evaluation_report_redacts_prompt_and_reference_text(self):
        from types import SimpleNamespace

        class FakeTokenizer:
            pad_token_id = 0
            eos_token_id = 2

        class FakeExpert:
            def __init__(self):
                self.weight = torch.nn.Parameter(torch.ones(1))

            def parameters(self):
                return [self.weight]

        class FakeModel:
            def __init__(self):
                expert = FakeExpert()
                self.adapter_layers = [SimpleNamespace(experts={EXPERT_ID: expert})]

            def eval(self):
                return self

            def forward_base(self, **kwargs):
                return SimpleNamespace(logits=torch.zeros((1, 3, 2)))

            def __call__(self, **kwargs):
                return SimpleNamespace(logits=torch.zeros((1, 3, 2)))

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "validation.jsonl"
            path.write_text(
                '{"prompt":"PRIVATE PROMPT A","response":"PRIVATE ANSWER A"}\n'
                '{"prompt":"PRIVATE PROMPT B","response":"PRIVATE ANSWER B"}\n',
                encoding="utf-8",
            )
            inputs = torch.tensor([[1, 2, 3]])
            labels = torch.tensor([[-100, -100, 1]])
            mask = torch.ones_like(inputs)
            with patch("evaluate_dhir2b_expert.read_rows", return_value=[{}, {}]):
                with patch("evaluate_dhir2b_expert.batch_rows", return_value=(inputs, labels, mask)):
                    metrics = evaluate(FakeModel(), FakeTokenizer(), path)

        self.assertEqual(metrics["validation_rows"], 2)
        self.assertEqual(len(metrics["rows"]), 2)
        for row in metrics["rows"]:
            self.assertNotIn("prompt", row)
            self.assertNotIn("reference_response", row)
        self.assertTrue(metrics["adapter_weights_unchanged_during_evaluation"])

    def make_payload(self, **overrides):
        payload = {
            "schema_version": 3,
            "status": "EXPERT_ADAPTER_TRAINED_UNVALIDATED",
            "architecture_version": ARCHITECTURE_VERSION,
            "expert_id": EXPERT_ID,
            "base_model_id": MODEL_ID,
            "base_revision": MODEL_REVISION,
            "vocab_size": 131072,
            "num_hidden_layers": 28,
            "data_sha256": TRAIN_SHA256,
            "tokenizer_sha256": "tokenizer-directory-hash",
            "steps_completed": 1,
            "training_objective": "assistant_completion_only",
            "expert_state_dict": {"layer_0.up.weight": torch.ones((2, 2))},
        }
        payload.update(overrides)
        return payload

    def test_load_trained_expert_requires_exact_provenance(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "expert.pt"
            torch.save(self.make_payload(), path)
            model = Mock()
            result = load_trained_expert(
                model, path, tokenizer_sha="tokenizer-directory-hash"
            )
        model.load_expert_state_dict.assert_called_once()
        called_expert_id, called_state = model.load_expert_state_dict.call_args.args
        self.assertEqual(called_expert_id, EXPERT_ID)
        self.assertEqual(set(called_state), {"layer_0.up.weight"})
        self.assertTrue(torch.equal(
            called_state["layer_0.up.weight"], torch.ones((2, 2))
        ))
        self.assertEqual(result["steps_completed"], 1)
        self.assertEqual(result["data_sha256"], TRAIN_SHA256)

    def test_load_trained_expert_rejects_dataset_or_tokenizer_mismatch(self):
        for overrides, tokenizer_sha in (
            ({"data_sha256": "wrong"}, "tokenizer-directory-hash"),
            ({}, "wrong-tokenizer"),
        ):
            with self.subTest(overrides=overrides, tokenizer_sha=tokenizer_sha):
                with tempfile.TemporaryDirectory() as directory:
                    path = Path(directory) / "expert.pt"
                    torch.save(self.make_payload(**overrides), path)
                    with self.assertRaisesRegex(ValueError, "provenance mismatch"):
                        load_trained_expert(Mock(), path, tokenizer_sha=tokenizer_sha)

    def test_load_trained_expert_rejects_untrained_state(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "expert.pt"
            torch.save(self.make_payload(steps_completed=0), path)
            with self.assertRaisesRegex(ValueError, "at least one optimizer step"):
                load_trained_expert(Mock(), path, tokenizer_sha="tokenizer-directory-hash")


    def test_independent_test_requires_exact_owner_approval_and_sha256(self):
        import hashlib
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data = root / "independent.jsonl"
            data.write_text(
                '{"prompt":"नया हिंदी प्रश्न","response":"सत्यापित उत्तर"}\n',
                encoding="utf-8",
            )
            sha = hashlib.sha256(data.read_bytes()).hexdigest()
            approval = root / "approval.json"
            document = {
                "schema_version": 1,
                "status": "APPROVED_FOR_INDEPENDENT_EVALUATION",
                "evaluation_role": "independent_test",
                "approved": True,
                "use_scope": "internal_research_only",
                "dataset_id": "local/neurocore_independent_test",
                "dataset_revision": "reviewed-immutable-revision-01",
                "dataset_sha256": sha,
                "approval_id": "OWNER-TEST-APPROVAL-001",
                "reviewer": "project-owner",
                "reviewed_at": "2026-11-30",
            }
            approval.write_text(json.dumps(document), encoding="utf-8")
            result = validate_independent_test_approval(approval, data)
            self.assertEqual(result["dataset_sha256"], sha)
            document["approved"] = False
            approval.write_text(json.dumps(document), encoding="utf-8")
            with self.assertRaisesRegex(PermissionError, "not been explicitly approved"):
                validate_independent_test_approval(approval, data)

    def test_independent_test_rejects_wrong_dataset_hash_and_mutable_revision(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data = root / "test.jsonl"
            data.write_text('{"prompt":"प्रश्न","response":"उत्तर"}\n', encoding="utf-8")
            approval = root / "approval.json"
            document = {
                "schema_version": 1,
                "status": "APPROVED_FOR_INDEPENDENT_EVALUATION",
                "evaluation_role": "independent_test",
                "approved": True,
                "use_scope": "internal_research_only",
                "dataset_id": "local/test",
                "dataset_revision": "main",
                "dataset_sha256": "0" * 64,
                "approval_id": "A-1",
                "reviewer": "reviewer",
                "reviewed_at": "2026-11-30",
            }
            approval.write_text(json.dumps(document), encoding="utf-8")
            with self.assertRaisesRegex(PermissionError, "immutable"):
                validate_independent_test_approval(approval, data)
            document["dataset_revision"] = "immutable-rev-1"
            approval.write_text(json.dumps(document), encoding="utf-8")
            with self.assertRaisesRegex(PermissionError, "SHA-256"):
                validate_independent_test_approval(approval, data)

    def test_independent_test_overlap_check_uses_normalized_prompts(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            train = root / "train.jsonl"
            selection = root / "selection.jsonl"
            test = root / "test.jsonl"
            train.write_text(
                '{"prompt":"  SAME   Prompt ","response":"उत्तर 1"}\n',
                encoding="utf-8",
            )
            selection.write_text(
                '{"prompt":"दूसरा प्रश्न","response":"उत्तर 2"}\n',
                encoding="utf-8",
            )
            test.write_text(
                '{"prompt":"same prompt","response":"बदला हुआ उत्तर"}\n',
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "overlaps training"):
                assert_independent_test_disjoint(train, selection, test)

    def test_independent_test_rejects_duplicate_test_prompts(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            train = root / "train.jsonl"
            selection = root / "selection.jsonl"
            test = root / "test.jsonl"
            train.write_text(
                '{"prompt":"प्रशिक्षण प्रश्न","response":"उत्तर"}\n',
                encoding="utf-8",
            )
            selection.write_text(
                '{"prompt":"चयन प्रश्न","response":"उत्तर"}\n',
                encoding="utf-8",
            )
            test.write_text(
                '{"prompt":"अलग प्रश्न","response":"उत्तर 1"}\n'
                '{"prompt":" अलग   प्रश्न ","response":"उत्तर 2"}\n',
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "duplicate normalized prompt"):
                assert_independent_test_disjoint(train, selection, test)


if __name__ == "__main__":
    unittest.main()
