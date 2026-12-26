from __future__ import annotations

import json
import subprocess
import tempfile
import unittest
from pathlib import Path

from build_neurocore_dna_helix_bundle import build_archive, build_bundle


class NeuroCoreDNAHelixBundleTests(unittest.TestCase):
    def make_repo(self, root: Path) -> None:
        subprocess.run(["git", "init", "-q"], cwd=root, check=True)
        subprocess.run(["git", "config", "user.name", "NDHM Test"], cwd=root, check=True)
        subprocess.run(["git", "config", "user.email", "ndhm-test@example.invalid"], cwd=root, check=True)
        files = {
            "models/neurocore_edge/config.json": json.dumps({
                "architecture_version": "test-pyramid-v1",
                "status": "UNTRAINED_INITIALIZATION_ONLY",
                "vocab_size": 4096,
                "num_control_codes": 32,
                "training": {"enabled": False, "status": "BLOCKED_PENDING_APPROVAL"},
            }),
            "models/neurocore_edge/module/core.py": "class Core:\n    pass\n",
            "models/neurocore_edge/open_model_registry.json": json.dumps({
                "sources": [{"source_key": "teacher-a", "repo_id": "org/teacher-a",
                             "revision": None, "readiness": "BLOCKED_PENDING_REVIEW"}]
            }),
            "models/neurocore_edge/benchmarks/external_source_registry.json": json.dumps({
                "evaluation_sources": [{"dataset_id": "org/eval-set",
                                        "status": "evaluation_only", "split": "test"}]
            }),
            "docs/neurocore_edge/README.md": "# Map\n",
            ".github/workflows/neurocore_example.yml": "name: test\n",
        }
        for rel, content in files.items():
            path = root / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding="utf-8")
        subprocess.run(["git", "add", "."], cwd=root, check=True)
        subprocess.run(["git", "commit", "-qm", "fixture"], cwd=root, check=True)

    def test_bundle_has_unique_pyramid_entities_and_external_refs(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            self.make_repo(root)
            bundle, summary = build_bundle(root)
            internal_ids = [row["entity_id"] for row in bundle["internal_map"]["entities"]]
            external_ids = [row["entity_id"] for row in bundle["external_map"]["entities"]]
            all_ids = internal_ids + external_ids
            self.assertEqual(len(all_ids), len(set(all_ids)))
            self.assertGreater(summary["directory_entities"], 0)
            self.assertGreater(summary["cross_links"], 0)
            self.assertEqual(summary["external_entities"], 2)
            self.assertEqual(bundle["model"]["status"], "UNTRAINED_INITIALIZATION_ONLY")
            self.assertFalse(bundle["runtime_contract"]["runtime_inference_ready"])

    def test_build_archive_exactly_roundtrips_real_repo_inventory(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            self.make_repo(root)
            archive = root / "out" / "model.ndhm"
            report_path = root / "out" / "report.json"
            restored = root / "out" / "restored.json"
            report = build_archive(root, archive, report_path, restored)
            self.assertEqual(report["status"], "PASS_EXACT_MAP_ROUNDTRIP_AND_HELIX_VALIDATION")
            self.assertTrue(report["roundtrip"]["exact_object_equality"])
            self.assertTrue(report["validation"]["map_only"])
            self.assertFalse(report["limitations"]["trained_checkpoint_payload_embedded"])
            self.assertTrue(archive.is_file())
            self.assertTrue(restored.is_file())
            saved_report = json.loads(report_path.read_text(encoding="utf-8"))
            self.assertEqual(saved_report["archive"]["sha256"], report["archive"]["sha256"])


if __name__ == "__main__":
    unittest.main()
