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
\n    def test_pinned_layer_contract_is_24_layers(self):
        self.assertEqual(len(NON_KDA_LAYER_INDICES),24)
        self.assertEqual(ATTENTION_SHAPES["self_attn.q_a_proj.weight"],[1536,7168])
        self.assertEqual(ATTENTION_SHAPES["self_attn.indexer.wq_b.weight"],[4096,1536])
        self.assertEqual(INDEX_TOPK,2048)

if __name__=="__main__":
    unittest.main()
