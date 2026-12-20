"""Each comparison changes one normalization choice at a time."""

import unittest

import grad
from experiments import variants
from train import objective


def response(length, reward):
    segment = grad.TokenSegment(
        tokens=[1] + [2] * length,
        weights=[0.0] + [1.0] * length,
        sampling_logprobs=[0.0] + [-0.5] * length,
    )
    return grad.Trajectory(segments=[segment], reward=reward)


class NormalizationTest(unittest.TestCase):
    def test_short_and_long_mistakes(self):
        for variant, settings in variants.items():
            standardized, fixed = settings["standardize"], settings["fixed_length"]
            with self.subTest(variant=variant):
                group = [response(2, 0), response(8, 0), response(2, 1)]
                batch, loss = objective([group], max_tokens=16, **settings)
                short, long, correct = list(batch)
                self.assertAlmostEqual(loss.scale, 1 / 3)
                self.assertEqual(short.weights[-1], 1 / (16 if fixed else 2))
                self.assertEqual(long.weights[-1], 1 / (16 if fixed else 8))
                self.assertEqual(short.weights[0], 0)
                self.assertEqual(short.advantages[-1], long.advantages[-1])
                self.assertGreater(correct.advantages[-1], 0)
                if standardized:
                    self.assertLess(short.advantages[-1], -1 / 3)
                else:
                    self.assertAlmostEqual(short.advantages[-1], -1 / 3)

    def test_tied_prompt_counts_in_the_mean_without_adding_a_gradient(self):
        tied = [response(2, 1), response(8, 1)]
        mixed = [response(2, 0), response(8, 1)]
        for settings in variants.values():
            batch, loss = objective([tied, mixed], max_tokens=16, **settings)
            self.assertEqual(loss.scale, 1 / 4)
            self.assertFalse(any(d.advantages[-1] for d in list(batch)[:2]))
            self.assertEqual(objective([tied], max_tokens=16, **settings), ([], None))

    def test_only_fixed_divisors_change_when_budget_doubles(self):
        for fixed in (False, True):

            def weight(budget):
                batch, _ = objective(
                    [[response(2, 0), response(8, 1)]],
                    max_tokens=budget,
                    fixed_length=fixed,
                )
                return list(batch)[0].weights[-1]

            self.assertEqual(weight(16), 1 / (16 if fixed else 2))
            self.assertEqual(weight(32), weight(16) / (2 if fixed else 1))
