import unittest
from cli.service import process_batch
from core.money import fmt_usd
from policies.discount import calc_discount_cents
from policies.tax import calc_tax_cents
from ingest.checks import has_id

class TestOrderEngine(unittest.TestCase):
    def test_float_rounding_1(self): self.assertEqual(process_batch([{"id":"1","subtotal":"19.99"}])["total_cents"], 1999)
    def test_float_rounding_2(self): self.assertEqual(process_batch([{"id":"2","subtotal":"29.99"}])["total_cents"], 2999)
    def test_float_rounding_3(self): self.assertEqual(process_batch([{"id":"3","subtotal":"1,000.10"}])["total_cents"], 100010)
    def test_exempt_order_ny(self): self.assertEqual(process_batch([{"id":"4","subtotal":"100.00","region":"US-NY","exempt":True}])["total_cents"], 10000)
    def test_exempt_order_ca(self): self.assertEqual(process_batch([{"id":"5","subtotal":"50.00","region":"US-CA","exempt":True}])["total_cents"], 5000)
    def test_non_exempt_ny(self): self.assertEqual(process_batch([{"id":"6","subtotal":"100.00","region":"US-NY","exempt":False}])["total_cents"], 10800)
    def test_vip_discount_or(self): self.assertEqual(process_batch([{"id":"7","subtotal":"100.00","tier":"vip","region":"US-OR"}])["total_cents"], 9000)
    def test_vip_exempt_ca(self): self.assertEqual(process_batch([{"id":"8","subtotal":"100.00","tier":"vip","region":"US-CA","exempt":True}])["total_cents"], 9000)
    def test_gold_discount(self): self.assertEqual(calc_discount_cents(10000, "gold"), 500)
    def test_standard_discount(self): self.assertEqual(calc_discount_cents(10000, "standard"), 0)
    def test_tax_ca(self): self.assertEqual(calc_tax_cents(10000, "US-CA"), 800)
    def test_tax_or(self): self.assertEqual(calc_tax_cents(10000, "US-OR"), 0)
    def test_tax_exempt(self): self.assertEqual(calc_tax_cents(10000, "US-NY", exempt=True), 0)
    def test_fmt_usd(self): self.assertEqual(fmt_usd(1999), "USD 19.99")
    def test_has_id_true(self): self.assertTrue(has_id({"id": "x"}))
    def test_has_id_false(self): self.assertFalse(has_id({}))
    def test_multi_batch(self): self.assertEqual(process_batch([{"id":"a","subtotal":"19.99"},{"id":"b","subtotal":"10.00","region":"US-NY","exempt":True}])["total_cents"], 2999)
    def test_count(self): self.assertEqual(process_batch([{"id":"a","subtotal":"1.00"},{"id":"b","subtotal":"2.00"}])["count"], 2)

if __name__ == "__main__":
    unittest.main()
