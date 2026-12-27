from __future__ import annotations
import unittest
from neurocore_kimi_dsa_cpu import KimiDSAError,KimiDSAState,NON_KDA_LAYER_INDICES

class DSAStreamStateTests(unittest.TestCase):
 def test_empty_state_tracks_layer_and_cache(self):
  s=KimiDSAState.empty(NON_KDA_LAYER_INDICES[0])
  self.assertEqual(s.token_count,0);self.assertEqual(s.positions,[])
 def test_cache_token_count_tracks_position_entries(self):
  s=KimiDSAState.empty(3);s.positions.extend([0,1,2])
  self.assertEqual(s.token_count,3)
if __name__=="__main__":unittest.main()
