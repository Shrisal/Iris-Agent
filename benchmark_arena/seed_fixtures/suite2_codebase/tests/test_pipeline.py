import unittest
from pkg.pipeline import run_pipeline

class TestPipeline(unittest.TestCase):
    def test_float_rounding_precision(self):
        # 19.99 * 100 in IEEE-754 is 1998.9999999999998 -> int() truncates to 1998!
        res = run_pipeline([{"id": "r1", "region": "OR", "amount": 19.99}])
        self.assertEqual(res["total_cents"], 1999)
        self.assertEqual(res["formatted"], "USD 19.99")

    def test_tax_and_discount(self):
        res = run_pipeline([{"id": "r2", "region": "US-NY", "amount": 100.00, "discount_pct": 10.0}])
        # 100 - 10% = 90.00 (9000c); +8% tax = 720c -> 9720c
        self.assertEqual(res["total_cents"], 9720)

if __name__ == "__main__":
    unittest.main()
