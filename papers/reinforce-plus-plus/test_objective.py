import unittest

import grad
from train import objective


def answer(reward, n=1):
    segment = grad.TokenSegment(
        tokens=[1] + [2] * n,
        weights=[0.0] + [1.0] * n,
        sampling_logprobs=[0.0] + [-0.5] * n,
    )
    return grad.Trajectory(segments=[segment], reward=reward)


class ScaleTest(unittest.TestCase):
    def test_one_scale_includes_uniform_groups(self):
        groups = [[answer(0), answer(1, 8)], [answer(1), answer(1)]]
        batch, _ = objective(groups, normalization="baseline")
        self.assertAlmostEqual(batch[0].advantages[-1], -(2**0.5))
        self.assertAlmostEqual(batch[1].advantages[-1], 2**0.5)
        self.assertEqual(batch[2].advantages[-1], 0)

    def test_global_signal_crosses_prompts(self):
        groups = [[answer(0), answer(0)], [answer(1), answer(1)]]
        self.assertFalse(objective(groups, normalization="baseline")[0])
        self.assertFalse(objective(groups, normalization="group")[0])
        batch, _ = objective(groups, normalization="global")
        self.assertLess(batch[0].advantages[-1], 0)
        self.assertGreater(batch[-1].advantages[-1], 0)
