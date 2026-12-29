import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from neurocore_prompt_conditioned_materialization import run
from neurocore_prompt_conditioned_weight_router import NUM_EXPERTS, NUM_LAYERS


def logits_for_all_layers():
    rows = {}
    for layer in range(NUM_LAYERS):
        scores = [-1000.0] * NUM_EXPERTS
        first = layer + 10
        second = layer + 200
        scores[first] = 0.95
        scores[second] = 0.85
        rows[layer] = scores
    return rows


class PromptConditionedMaterializationTests(unittest.TestCase):
    def _call_with_mock(self, materialize_layer_ids=None):
        with tempfile.TemporaryDirectory() as temp:
            report_path = Path(temp) / "report.json"
            with patch(
                "neurocore_prompt_conditioned_materialization.materialize_multi_layer",
                return_value={"status": "MOCK_MATERIALIZATION", "results": []},
            ) as materialize:
                report = run(
                    atlas_dir=Path(temp) / "atlas",
                    output_dir=Path(temp) / "weights",
                    report_path=report_path,
                    prompt="unit-test prompt",
                    gate_logits_by_layer=logits_for_all_layers(),
                    top_k=2,
                    token=None,
                    gate_logits_origin="deterministic_workflow_fixture",
                    materialize_layer_ids=materialize_layer_ids,
                )
                self.assertTrue(report_path.is_file())
                persisted = json.loads(report_path.read_text(encoding="utf-8"))
                self.assertEqual(persisted["prompt_conditioned_route"]["layer_count_routed"], 93)
                self.assertEqual(persisted["materialization_scope"], report["materialization_scope"])
                return report, materialize.call_args.kwargs["layer_expert_requests"]

    def test_full_93_layer_trace_materializes_only_requested_boundary_layers(self):
        report, requests = self._call_with_mock([92, 0, 46])
        self.assertEqual(report["prompt_conditioned_route"]["layer_count_routed"], 93)
        self.assertEqual(report["materialization_scope"]["route_trace_layer_ids"], list(range(93)))
        self.assertEqual(report["materialization_scope"]["materialized_layer_ids"], [0, 46, 92])
        self.assertEqual(
            report["materialization_scope"]["routed_but_not_materialized_layer_ids"],
            [layer for layer in range(93) if layer not in (0, 46, 92)],
        )
        self.assertEqual(report["materialization_scope"]["materialized_projection_count_expected"], 18)
        self.assertEqual([layer for layer, _ in requests], [0, 46, 92])
        self.assertEqual([experts for _, experts in requests], [[10, 200], [56, 246], [102, 292]])

    def test_default_materialization_covers_every_routed_layer(self):
        report, requests = self._call_with_mock()
        self.assertEqual(report["materialization_scope"]["materialized_layer_ids"], list(range(93)))
        self.assertTrue(report["materialization_scope"]["all_route_layers_materialized"])
        self.assertEqual(len(requests), 93)
        self.assertEqual(report["materialization_scope"]["materialized_projection_count_expected"], 93 * 2 * 3)

    def test_rejects_duplicate_materialization_layers(self):
        with self.assertRaisesRegex(ValueError, "must not contain duplicates"):
            self._call_with_mock([0, 0])

    def test_rejects_layer_not_present_in_route(self):
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaisesRegex(ValueError, "absent from route trace"):
                run(
                    atlas_dir=Path(temp) / "atlas",
                    output_dir=Path(temp) / "weights",
                    report_path=Path(temp) / "report.json",
                    prompt="unit-test prompt",
                    gate_logits_by_layer={0: logits_for_all_layers()[0]},
                    top_k=2,
                    token=None,
                    gate_logits_origin="deterministic_workflow_fixture",
                    materialize_layer_ids=[92],
                )

    def test_rejects_invalid_or_empty_materialization_layer_list(self):
        with tempfile.TemporaryDirectory() as temp:
            for values in ([], [-1], [93], [True]):
                with self.subTest(values=values):
                    with self.assertRaises(ValueError):
                        run(
                            atlas_dir=Path(temp) / "atlas",
                            output_dir=Path(temp) / "weights",
                            report_path=Path(temp) / "report.json",
                            prompt="unit-test prompt",
                            gate_logits_by_layer={0: logits_for_all_layers()[0]},
                            top_k=2,
                            token=None,
                            gate_logits_origin="deterministic_workflow_fixture",
                            materialize_layer_ids=values,
                        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
