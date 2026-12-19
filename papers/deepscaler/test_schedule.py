import unittest

from experiments import variants
from train import budget


class BudgetTest(unittest.TestCase):
    def test_schedule_order_and_total(self):
        def caps(name):
            return [budget(i, 6, 768, **variants[name]) for i in range(6)]

        self.assertEqual(caps("progressive"), [256, 256, 512, 512, 768, 768])
        self.assertEqual(caps("reverse"), caps("progressive")[::-1])
        self.assertEqual(sum(caps("fixed")), sum(caps("progressive")))
        self.assertGreater(sum(caps("long")), sum(caps("progressive")))

    def test_short_runs_stay_in_bounds(self):
        self.assertEqual(budget(0, 1, 1, (1, 2, 3)), 1)
        with self.assertRaises(ValueError):
            budget(0, 1, 768, (4,))
