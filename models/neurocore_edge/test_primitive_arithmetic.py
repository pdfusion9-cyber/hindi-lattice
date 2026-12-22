import json, tempfile, unittest
from pathlib import Path
from primitive_arithmetic import (PrimitiveArithmeticTable, build_numeric_primitive_payload,
 normalize_decimal_digits, grapheme_like_clusters, character_primitive, write_numeric_primitive_payload)

class PrimitiveArithmeticTests(unittest.TestCase):
 def table(self):
  tmp=tempfile.TemporaryDirectory(); root=Path(tmp.name); write_numeric_primitive_payload(root)
  return tmp,PrimitiveArithmeticTable(root)
 def test_all_100_pairs_and_digit_facts(self):
  p=build_numeric_primitive_payload(); self.assertEqual(len(p["digit_pairs"]),100);self.assertEqual(len(p["digits"]),10)
 def test_arabic_devanagari_bengali_digits(self):
  self.assertEqual(normalize_decimal_digits("१२३৪٥"),"12345")
 def test_add_subtract_multiply_and_large_values(self):
  tmp,t=self.table()
  self.assertEqual(t.add("999999999999","1"),"1000000000000")
  self.assertEqual(t.subtract("1000","999"),"1")
  self.assertEqual(t.subtract("5","12"),"-7")
  self.assertEqual(t.multiply("123456789","987654321"),"121932631112635269")
  tmp.cleanup()
 def test_division_fraction_and_zero(self):
  tmp,t=self.table();self.assertEqual(t.divide_digit_pair(6,4),"3/2")
  with self.assertRaises(ZeroDivisionError):t.calculate(4,"/",0)
  tmp.cleanup()
 def test_expression_cache(self):
  tmp,t=self.table();t.calculate(23,"*",17);t.calculate(23,"*",17)
  self.assertEqual(t.stats()["expression_cache_hits"],1);tmp.cleanup()
 def test_unicode_character_metadata_and_clusters(self):
  self.assertEqual(character_primitive("५")["decimal_value"],5)
  self.assertTrue(any("क्ष" in c for c in grapheme_like_clusters("क्षेत्र")))
 def test_no_bool_and_invalid_digit(self):
  tmp,t=self.table()
  with self.assertRaises(TypeError):t.add(True,1)
  with self.assertRaises(ValueError):t.digit_pair(10,1)
  tmp.cleanup()
if __name__=="__main__":unittest.main()
