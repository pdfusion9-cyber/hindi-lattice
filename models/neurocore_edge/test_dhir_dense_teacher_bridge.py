from __future__ import annotations
import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
from dhir_dense_teacher_bridge import StreamingActivationProjector, audit_teacher_to_dense_student, tokenizer_vocab_fingerprint

def profiles():
    teacher = {
        "model_type": "dhir_moe", "vocab_size": 131072, "hidden_size": 2560,
        "num_hidden_layers": 28, "num_attention_heads": 20, "num_key_value_heads": 5,
        "head_dim": 128, "moe_intermediate_size": 1536, "num_local_experts": 12,
        "num_experts_per_tok": 2, "rope_theta": 10000000.0, "tie_word_embeddings": False,
    }
    student = {
        "model_type": "dhir", "vocab_size": 131072, "hidden_size": 2048,
        "intermediate_size": 8192, "num_hidden_layers": 28,
        "num_attention_heads": 16, "num_key_value_heads": 8,
        "head_dim": 128, "rope_theta": 1000000.0, "tie_word_embeddings": True,
    }
    return teacher, student

class DenseTeacherBridgeTests(unittest.TestCase):
    def test_dhir5b_to_dhir2b_requires_dense_distillation(self):
        teacher, student = profiles()
        report = audit_teacher_to_dense_student(
            teacher, student, teacher_vocab_sha256="a"*64, student_vocab_sha256="a"*64,
            teacher_vocab_size=131072, student_vocab_size=131072,
            teacher_model_id="zenteiq-ai/Dhir-5B-A1.7B", teacher_revision="a"*40,
            student_model_id="zenteiq-ai/Dhir-2B", student_revision="b"*40)
        self.assertEqual(report["decision"], "LAYERWISE_DENSE_DISTILLATION_REQUIRED")
        self.assertTrue(report["compatibility"]["tokenizer_id_space_identical"])
        self.assertEqual(len(report["compatibility"]["one_to_one_layer_pairs"]), 28)
        self.assertTrue(report["transfer_policy"]["requires_moe_to_dense_function_distillation"])
        self.assertTrue(report["transfer_policy"]["student_remains_dense"])
        self.assertFalse(report["transfer_policy"]["direct_cross_model_tensor_copy_allowed"])
        self.assertFalse(report["transfer_policy"]["new_experts_allowed"])
        self.assertFalse(report["transfer_policy"]["lora_allowed"])

    def test_qwen_like_teacher_requires_tokenizer_remap(self):
        teacher = {"model_type":"qwen4_moe","vocab_size":248320,"hidden_size":2048,
                   "num_hidden_layers":40,"num_attention_heads":16,"num_key_value_heads":2,
                   "num_local_experts":256,"num_experts_per_tok":8}
        student = profiles()[1]
        report = audit_teacher_to_dense_student(
            teacher, student, teacher_vocab_sha256="c"*64, student_vocab_sha256="a"*64,
            teacher_vocab_size=248320, student_vocab_size=131072,
            teacher_model_id="Qwen/Qwen4-35B-A3B", teacher_revision="c"*40,
            student_model_id="zenteiq-ai/Dhir-2B", student_revision="b"*40)
        self.assertEqual(report["decision"], "TOKENIZER_ALIGNMENT_AND_TEACHER_DISTILLATION_REQUIRED")
        self.assertFalse(report["compatibility"]["tokenizer_id_space_identical"])
        self.assertEqual(report["compatibility"]["one_to_one_layer_pairs"], [])
        self.assertFalse(report["transfer_policy"]["direct_cross_model_tensor_copy_allowed"])

    def test_revision_must_be_immutable(self):
        teacher, student = profiles()
        with self.assertRaises(ValueError):
            audit_teacher_to_dense_student(
                teacher, student, teacher_vocab_sha256="a", student_vocab_sha256="a",
                teacher_vocab_size=131072, student_vocab_size=131072,
                teacher_model_id="teacher", teacher_revision="main",
                student_model_id="student", student_revision="b"*40)

    def test_tokenizer_fingerprint_includes_added_tokens_and_ids(self):
        with tempfile.TemporaryDirectory() as temp:
            p1, p2 = Path(temp)/"a.json", Path(temp)/"b.json"
            data = {"model":{"vocab":{"a":0,"b":1}},"added_tokens":[{"id":2,"content":"<e>"}]}
            p1.write_text(json.dumps(data), encoding="utf-8")
            p2.write_text(json.dumps(data), encoding="utf-8")
            hash1, size1 = tokenizer_vocab_fingerprint(p1)
            hash2, size2 = tokenizer_vocab_fingerprint(p2)
        self.assertEqual(hash1, hash2)
        self.assertEqual(size1, 3)
        self.assertEqual(size2, 3)

    def test_streaming_ridge_projection_recovers_linear_map(self):
        rng = np.random.default_rng(9)
        x_train, x_val = rng.normal(size=(600,5)), rng.normal(size=(200,5))
        true_w = rng.normal(size=(5,3))
        y_train, y_val = x_train @ true_w, x_val @ true_w
        left, right = StreamingActivationProjector(5,3,1e-8), StreamingActivationProjector(5,3,1e-8)
        left.add_batch(x_train[:300], y_train[:300], split="train")
        right.add_batch(x_train[300:], y_train[300:], split="train")
        left.add_batch(x_val, y_val, split="validation")
        left.merge(right)
        projection = left.fit(minimum_training_rows=500)
        self.assertLess(left.validation_mse(projection), 1e-10)
        self.assertEqual(projection.shape, (5,3))

    def test_validation_rows_are_not_used_to_fit(self):
        projector = StreamingActivationProjector(2,2,0.1)
        projector.add_batch(np.eye(2), np.eye(2), split="validation")
        with self.assertRaises(ValueError):
            projector.fit()

    def test_projection_file_is_not_student_parameter(self):
        projector = StreamingActivationProjector(2,2,0.1)
        x = np.eye(2)
        projector.add_batch(x,x,split="train")
        projector.add_batch(x,x,split="validation")
        projection = projector.fit()
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp)/"layer-0.npz"
            projector.save(out,projection,layer_index=0)
            saved = np.load(out,allow_pickle=False)
            metadata = json.loads(str(saved["metadata"]))
        self.assertFalse(metadata["attached_to_student_model"])
        self.assertEqual(metadata["kind"],"calibration_projection_not_student_parameter")

if __name__ == "__main__":
    unittest.main()
