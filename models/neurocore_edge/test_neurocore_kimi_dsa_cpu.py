from __future__ import annotations
import unittest
from neurocore_kimi_dsa_cpu import (
    KimiDSAError, causal_dsa_topk, dsa_topk_for_query, layer_norm, rms_norm, rope_vector,
    NON_KDA_LAYER_INDICES, ATTENTION_SHAPES, INDEX_TOPK,
)

class KimiDSACPUTests(unittest.TestCase):
    def test_short_context_selects_all_causal_keys(self):
        q=[[[1.0,0.0]] for _ in range(3)]
        k=[[1.0,0.0] for _ in range(3)]
        gates=[[1.0] for _ in range(3)]
        self.assertEqual(causal_dsa_topk(q,k,gates,topk=3),[[0],[0,1],[0,1,2]])

    def test_long_context_selects_topk_with_causal_limit(self):
        q=[[[1.0,0.0]] for _ in range(4)]
        k=[[float(i),0.0] for i in range(4)]
        gates=[[1.0] for _ in range(4)]
        got=causal_dsa_topk(q,k,gates,topk=2)
        self.assertEqual(got[0],[0])
        self.assertEqual(got[1],[0,1])
        self.assertEqual(got[2],[1,2])
        self.assertEqual(got[3],[2,3])

    def test_dsa_zero_scores_stable_tie_break(self):
        q=[[[0.0,0.0]] for _ in range(3)]
        k=[[1.0,0.0] for _ in range(3)]
        gates=[[1.0] for _ in range(3)]
        self.assertEqual(causal_dsa_topk(q,k,gates,topk=2)[2],[0,1])

    def test_rms_norm_reference(self):
        out=rms_norm([[3.0,4.0]],[1.0,1.0],eps=0.0+1e-5)
        self.assertAlmostEqual(out[0][0],0.848528,places=5)
        self.assertAlmostEqual(out[0][1],1.131371,places=5)

    def test_layer_norm_reference(self):
        out=layer_norm([[1.0,2.0,3.0]],[1.0,1.0,1.0],[0.0,0.0,0.0],eps=1e-5)
        self.assertAlmostEqual(sum(out[0]),0.0,places=5)
        self.assertAlmostEqual(out[0][0],-1.2247,places=3)

    def test_rope_vector_is_identity_at_position_zero(self):
        x=[1.0,2.0,3.0,4.0]
        self.assertEqual(rope_vector(x,0),x)

    def test_invalid_sequence_shapes_rejected(self):
        with self.assertRaises(KimiDSAError):
            causal_dsa_topk([[[1.0]]],[],[[1.0]])
        with self.assertRaises(KimiDSAError):
            rms_norm([[1.0,2.0]],[1.0])


    def test_single_query_topk_respects_causal_cache_and_ties(self):
        q=[[1.0,0.0],[0.0,1.0]]
        keys=[[1.0,0.0],[0.0,1.0],[1.0,1.0]]
        self.assertEqual(dsa_topk_for_query(q,keys,[1.0,1.0],topk=2),[0,2])

    def test_single_query_topk_rejects_invalid_gate_shape(self):
        with self.assertRaises(KimiDSAError):
            dsa_topk_for_query([[1.0,0.0]],[[1.0,0.0]],[1.0,2.0],topk=1)


    def test_head_gate_and_query_scales_match_official_factorized_score(self):
        # Official reference applies q_scale=1/sqrt(head_dim) and
        # head_gate_scale=1/sqrt(num_heads) separately before ReLU-dot sum.
        q=[[1.0,0.0],[0.0,1.0]]
        keys=[[1.0,0.0],[0.0,1.0],[1.0,1.0]]
        gates=[1.0,1.0]
        direct=[]
        for key in keys:
            direct.append(sum(
                max(0.0,sum(a*b for a,b in zip(head,key)))
                * gate / (2.0**0.5) / (2.0**0.5)
                for head,gate in zip(q,gates)
            ))
        for actual, expected in zip(direct, [0.5, 0.5, 1.0]):
            self.assertAlmostEqual(actual, expected, places=14)
        # Runtime returns selected key indices in ascending causal order;
        # score ranking is used only to choose the set, not to order the result.
        expected = sorted(
            i for _, i in sorted(
                ((score, i) for i, score in enumerate(direct)),
                key=lambda row: (-row[0], row[1]),
            )[:2]
        )
        self.assertEqual(
            dsa_topk_for_query(q, keys, gates, topk=2),
            expected,
        )

    def test_long_context_topk_keeps_causal_2048_keys(self):
        sequence = INDEX_TOPK + 1
        queries = [[[1.0]] for _ in range(sequence)]
        keys = [[float(index + 1)] for index in range(sequence)]
        gates = [[1.0] for _ in range(sequence)]

        selected = causal_dsa_topk(queries, keys, gates, topk=INDEX_TOPK)

        self.assertEqual(selected[0], [0])
        self.assertEqual(selected[INDEX_TOPK - 1], list(range(INDEX_TOPK)))
        self.assertEqual(
            selected[INDEX_TOPK],
            list(range(1, INDEX_TOPK + 1)),
        )

    def test_incremental_topk_boundary_2048_to_2049(self):
        keys = [[float(index + 1)] for index in range(INDEX_TOPK + 1)]
        query = [[1.0]]
        gates = [1.0]

        self.assertEqual(
            dsa_topk_for_query(query, keys[:INDEX_TOPK], gates, topk=INDEX_TOPK),
            list(range(INDEX_TOPK)),
        )
        self.assertEqual(
            dsa_topk_for_query(query, keys, gates, topk=INDEX_TOPK),
            list(range(1, INDEX_TOPK + 1)),
        )

    def test_pinned_layer_contract_is_24_layers(self):
        self.assertEqual(len(NON_KDA_LAYER_INDICES),24)
        self.assertEqual(ATTENTION_SHAPES["self_attn.q_a_proj.weight"],[1536,7168])
        self.assertEqual(ATTENTION_SHAPES["self_attn.indexer.wq_b.weight"],[4096,1536])
        self.assertEqual(INDEX_TOPK,2048)

if __name__=="__main__":
    unittest.main()
