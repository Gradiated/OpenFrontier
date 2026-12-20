"""One fixed policy. Only the data changes."""

import json
import tempfile
import unittest
from pathlib import Path

from grad.policies import TurnResult
from runtime.driver import load_environment


class FixedAnswer:
    label = "fixed-answer"

    def info(self):
        return {"label": self.label}

    def turn(self, req):
        self.prompt = req.messages[-1]["content"]
        return TurnResult(
            message={"role": "assistant", "content": "5"},
            text="5",
            prompt_tokens=[1],
            tokens=[2],
            logprobs=[-0.1],
        )


class InputTest(unittest.TestCase):
    def test_edit_then_swap(self):
        policy = FixedAnswer()

        def attempt(path, prompt, answer):
            path.write_text(json.dumps({"prompt": prompt, "answer": answer}) + "\n")
            env, tasks = load_environment("math-reasoning", path)
            [[result]] = env.rollout_groups(policy, tasks, group_size=1)
            self.assertEqual(policy.prompt, prompt)
            self.assertFalse(result.failed)
            return result.reward

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "train.jsonl"
            self.assertEqual(attempt(path, "2+3?", "5"), 1)
            self.assertEqual(attempt(path, "2+4?", "6"), 0)
            self.assertEqual(attempt(path.with_name("more.jsonl"), "10/2?", "5"), 1)
