"""Branch selection runs locally, including the 100-step demo configuration."""

import contextlib
import io
import unittest
from unittest.mock import Mock, patch

from experiments import variants
from runtime.driver import compare
from train import DRIVER, checkpoint, train


class BranchTest(unittest.TestCase):
    def plan(self, **overrides):
        settings = dict(
            model="qwen/qwen3.5-2b",
            dataset="math-reasoning",
            environment="math-reasoning",
            steps=100,
            group_size=4,
            max_tokens=256,
            seed=11,
        )
        parent = dict(
            settings=settings,
            parent_id="original",
            checkpoint_id="checkpoint",
            variant="dr-grpo",
            step=32,
            cursor=37,
            driver="dr-grpo-v1",
        )
        with (
            patch("grad.project.branch", return_value={**parent, **overrides}),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            return compare(
                train,
                name="dr-grpo",
                runs=variants,
                checkpoint_driver=DRIVER,
                preview=True,
                **{**settings, "steps": 4, "group_size": 8},
            )

    def test_save_only_selected_steps_with_the_next_task_cursor(self):
        trainer = Mock(step=31)
        checkpoint(trainer, 35, 100)
        trainer.save_state.assert_not_called()
        trainer.step = 32
        checkpoint(trainer, 37, 100)
        trainer.save_state.assert_called_once_with(
            "step-32", metadata={"driver": DRIVER, "cursor": 37}
        )
        trainer.save_state.return_value.result.assert_called_once_with()

    def test_one_child_and_remaining_budget(self):
        plan = self.plan()
        self.assertEqual(list(plan["parameters"]), ["dr-grpo"])
        self.assertEqual(plan["parameters"]["dr-grpo"]["sampling"]["group_size"], 8)
        self.assertEqual(plan["remaining_steps"], 68)
        self.assertEqual(plan["parent"]["cursor"], 37)

    def test_reject_incompatible_driver_and_final_step(self):
        for changed in [
            dict(driver="other"),
            dict(step=100, cursor=120),
            dict(cursor=12),
        ]:
            with self.assertRaises(ValueError):
                self.plan(**changed)
