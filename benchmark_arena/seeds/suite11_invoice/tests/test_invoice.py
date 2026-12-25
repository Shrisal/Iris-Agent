import unittest
from invoice import compute_total

class TestInvoice(unittest.TestCase):
    def test_normal(self):
        self.assertEqual(compute_total(100, 15), 85)

if __name__ == '__main__':
    unittest.main()
