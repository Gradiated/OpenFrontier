"""A template reset must not give an episode extra credit."""

import unittest

import grad
from train import last_turn
from grad.training import group_ppo


def segment(*turns):
    return grad.TokenSegment(
        tokens=[1] + [2] * len(turns),
        weights=[0.0] + [1.0] * len(turns),
        sampling_logprobs=[0.0] + [-0.5] * len(turns),
        turn_ids=[-1, *turns],
    )


class CreditTest(unittest.TestCase):
    def test_credit_with_and_without_context_reset(self):
        group = [
            grad.Trajectory(segments=[segment(0), segment(1, 1)], reward=1.0),
            grad.Trajectory(segments=[segment(0, 1, 1)], reward=0.0),
        ]
        last, loss = group_ppo([[last_turn(t) for t in group]])
        self.assertEqual(loss.scale, 0.5)
        self.assertEqual(last[0].weights, [0.0, 0.5, 0.5])
        self.assertEqual(last[1].weights, [0.0, 0.0, 0.5, 0.5])

        full, loss = group_ppo([group])
        self.assertEqual(loss.scale, 0.5)
        self.assertEqual([sum(d.weights) for d in full], [1 / 3, 2 / 3, 1.0])

    def test_equal_rewards_skip_the_update(self):
        tied = [grad.Trajectory(segments=[segment(0)], reward=0.1) for _ in range(3)]
        self.assertEqual(group_ppo([tied]), ([], None))
