import tempfile
import unittest
from pathlib import Path
from primitive_arithmetic import (
    PrimitiveArithmeticTable, build_numeric_primitive_payload,
    calculate_prompt_expressions, character_primitive,
    format_prompt_calculation_context, get_default_primitive_arithmetic_table,
    grapheme_like_clusters, normalize_decimal_digits, write_numeric_primitive_payload,
)
class PrimitiveArithmeticTests(unittest.TestCase):
    def table(self):
        tmp=tempfile.TemporaryDirectory(); root=Path(tmp.name); write_numeric_primitive_payload(root)
        return tmp,PrimitiveArithmeticTable(root)
    def test_all_100_pairs_and_digit_facts(self):
        p=build_numeric_primitive_payload(); self.assertEqual(len(p["digit_pairs"]),100); self.assertEqual(len(p["digits"]),10)
    def test_arabic_devanagari_bengali_digits(self):
        self.assertEqual(normalize_decimal_digits("१२३৪٥"),"12345")
    def test_add_subtract_multiply_and_large_values(self):
        tmp,t=self.table(); self.assertEqual(t.add("999999999999","1"),"1000000000000"); self.assertEqual(t.subtract("1000","999"),"1"); self.assertEqual(t.subtract("5","12"),"-7"); self.assertEqual(t.multiply("123456789","987654321"),"121932631112635269"); tmp.cleanup()
    def test_multiplication_matches_integer_oracle_for_all_two_digit_pairs(self):
        tmp, t = self.table()
        for left in range(100):
            for right in range(100):
                self.assertEqual(
                    t.multiply(left, right),
                    str(left * right),
                    msg=f"multiplication mismatch: {left} * {right}",
                )
        tmp.cleanup()

    def test_signed_arithmetic_and_exact_division(self):
        tmp,t=self.table(); self.assertEqual(t.calculate(-5,"+",2)["result"],"-3"); self.assertEqual(t.calculate(5,"+",-2)["result"],"3"); self.assertEqual(t.calculate(-5,"×",-2)["result"],"10"); self.assertEqual(t.calculate(5,"÷",-2)["result"],"-5/2"); self.assertEqual(t.calculate(5,"-",12)["result"],"-7"); tmp.cleanup()
    def test_division_by_zero_is_reported(self):
        tmp,t=self.table()
        with self.assertRaises(ZeroDivisionError): t.calculate(4,"/",0)
        self.assertEqual(calculate_prompt_expressions("8 ÷ 0",t)[0]["status"],"UNDEFINED_DIVISION_BY_ZERO"); tmp.cleanup()
    def test_prompt_parser_and_context(self):
        tmp,t=self.table()
        ops=calculate_prompt_expressions("१२३ + ४५६ तथा ७ ÷ २ तथा -५ × -२",t)
        self.assertEqual([x.get("result") for x in ops],["579","7/2","10"])
        context=format_prompt_calculation_context(ops)
        self.assertIn("Exact result: 579",context)
        self.assertGreaterEqual(len(context.splitlines()),5)
        tmp.cleanup()
    def test_cache(self):
        tmp,t=self.table(); t.calculate(23,"*",17); t.calculate(23,"*",17); self.assertEqual(t.stats()["expression_cache_hits"],1); tmp.cleanup()
    def test_default_table_singleton(self):
        a=get_default_primitive_arithmetic_table(); self.assertIs(a,get_default_primitive_arithmetic_table()); self.assertEqual(a.calculate(12,"*",12)["result"],"144")
    def test_unicode_clusters(self):
        self.assertEqual(character_primitive("५")["decimal_value"],5); self.assertTrue(any("क्ष" in x for x in grapheme_like_clusters("क्षेत्र")))
    def test_reject_bool(self):
        tmp,t=self.table()
        with self.assertRaises(TypeError): t.add(True,1)
        with self.assertRaises(ValueError): t.digit_pair(10,1)
        tmp.cleanup()
if __name__=="__main__": unittest.main(verbosity=2)
