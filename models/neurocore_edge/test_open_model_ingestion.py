import hashlib
import unittest
from open_model_ingestion import analyze_compatibility, verify_weight_shard_bytes


def valid_source(**overrides):
    source = {
        "repo_id": "org/teacher",
        "revision": "0123456789abcdef0123456789abcdef01234567",
        "artifact_kind": "full_model",
        "license_reviewed": True,
        "license_id": "Apache-2.0",
        "license_terms_url": "https://example.org/license",
        "internal_research_allowed": True,
        "commercial_training_allowed": False,
        "access": "public",
        "hashes": {"config_sha256": "a"*64, "tokenizer_sha256": "b"*64,
                   "weight_shards": [{"name": "model-00001.safetensors", "sha256": "c"*64}]},
        "architecture": {"architecture_version": "teacher-v1", "model_type": "causal_lm",
                         "hidden_size": 1024, "vocab_size": 50000, "effective_layers": 24},
        "text_generation_available": True,
        "distillation_task_modality": "text",
        "modalities": ["text"],
    }
    source.update(overrides)
    return source


def valid_student(**overrides):
    student = {
        "base_checkpoint_status": "TRAINED_BASE_CHECKPOINT",
        "base_fingerprint": "d"*64,
        "tokenizer_available": True,
        "tokenizer_sha256": "e"*64,
        "distillation_dataset_approved": True,
        "supported_modalities": ["text"],
        "architecture": {"architecture_version": "neurocore-0.3.2", "model_type": "neurocore_edge_moe",
                         "hidden_size": 2048, "vocab_size": 65536, "effective_layers": 24},
    }
    student.update(overrides)
    return student


class OpenModelIngestionTests(unittest.TestCase):
    def test_architecture_mismatch_uses_sequence_distillation(self):
        result = analyze_compatibility(valid_source(), valid_student())
        self.assertEqual(result["status"], "SEQUENCE_DISTILLATION")
        self.assertTrue(result["allowed"])
        self.assertTrue(result["student_tokenizer_used"])
        self.assertFalse(result["raw_cross_model_tensor_copy"])

    def test_direct_import_requires_exact_architecture_tokenizer_and_reviewed_map(self):
        student = valid_student()
        source = valid_source(
            architecture=student["architecture"],
            hashes={"config_sha256":"a"*64, "tokenizer_sha256":student["tokenizer_sha256"],
                    "weight_shards":[{"name":"model.safetensors","sha256":"c"*64}]},
            explicit_tensor_map=[{"source":"layer.x","target":"layer.x"}],
            tensor_shapes_verified=True, tensor_semantics_reviewed=True)
        self.assertEqual(analyze_compatibility(source, student)["status"], "DIRECT_IMPORT")

    def test_adapter_import_requires_exact_base_and_tokenizer(self):
        student = valid_student()
        source = valid_source(artifact_kind="peft_adapter",
            adapter_base_fingerprint=student["base_fingerprint"],
            adapter_target_shapes_match=True, adapter_semantics_reviewed=True,
            hashes={"config_sha256":"a"*64, "tokenizer_sha256":student["tokenizer_sha256"],
                    "weight_shards":[{"name":"adapter.safetensors","sha256":"c"*64}]})
        self.assertEqual(analyze_compatibility(source, student)["status"], "ADAPTER_IMPORT")
        source["adapter_base_fingerprint"] = "f"*64
        self.assertEqual(analyze_compatibility(source, student)["status"], "SEQUENCE_DISTILLATION")

    def test_missing_student_base_blocks_transfer(self):
        result = analyze_compatibility(valid_source(), valid_student(base_checkpoint_status="UNTRAINED_INITIALIZATION_ONLY"))
        self.assertEqual(result["status"], "BLOCKED_STUDENT_BASE_UNAVAILABLE")

    def test_missing_student_tokenizer_blocks_transfer(self):
        result = analyze_compatibility(valid_source(), valid_student(tokenizer_available=False))
        self.assertEqual(result["status"], "BLOCKED_STUDENT_TOKENIZER_UNAVAILABLE")

    def test_unpinned_revision_is_blocked(self):
        self.assertEqual(analyze_compatibility(valid_source(revision="main"), valid_student())["status"],
                         "BLOCKED_UNPINNED_REVISION")

    def test_unreviewed_license_is_blocked(self):
        self.assertEqual(analyze_compatibility(valid_source(license_reviewed=False), valid_student())["status"],
                         "BLOCKED_LICENSE_REVIEW")

    def test_internal_permission_does_not_grant_commercial_training(self):
        self.assertEqual(analyze_compatibility(valid_source(), valid_student(),
                         intended_use="commercial_training")["status"], "BLOCKED_USE_PERMISSION")

    def test_gated_source_requires_terms_acceptance(self):
        self.assertEqual(analyze_compatibility(valid_source(access="gated"), valid_student())["status"],
                         "BLOCKED_ACCESS_TERMS")

    def test_unapproved_student_corpus_blocks_distillation(self):
        self.assertEqual(analyze_compatibility(valid_source(), valid_student(distillation_dataset_approved=False))["status"],
                         "BLOCKED_STUDENT_DATA_APPROVAL")

    def test_audio_only_teacher_rejected_for_text_student(self):
        source = valid_source(text_generation_available=False, distillation_task_modality="audio", modalities=["audio"])
        self.assertEqual(analyze_compatibility(source, valid_student())["status"], "REJECT_UNSUPPORTED_TRANSFER")

    def test_weight_shard_bytes_are_verified_and_extras_rejected(self):
        payload = b"small test weight shard"
        expected = [{"name":"model.safetensors","sha256":hashlib.sha256(payload).hexdigest()}]
        self.assertEqual(verify_weight_shard_bytes(expected, {"model.safetensors":payload})["status"],
                         "WEIGHT_SHARDS_VERIFIED")
        with self.assertRaises(ValueError):
            verify_weight_shard_bytes(expected, {"model.safetensors":b"tampered"})
        with self.assertRaises(ValueError):
            verify_weight_shard_bytes(expected, {"model.safetensors":payload,"extra.bin":b"extra"})


if __name__ == "__main__":
    unittest.main()
