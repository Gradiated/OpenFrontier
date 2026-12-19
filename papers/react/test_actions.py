import unittest


import grad
from train import example


class ActionTest(unittest.TestCase):
    def test_only_explanations_change(self):
        task = grad.Task(
            messages=[
                {"role": "user", "content": "Find the colour"},
                {
                    "role": "assistant",
                    "content": "Read it",
                    "tool_calls": [{"id": "a"}],
                },
                {"role": "tool", "content": "blue"},
            ],
            metadata={"tools": [{"type": "function", "function": {"name": "bash"}}]},
        )
        plain = example(task, explain=False, last_only=False)
        full = example(task, explain=True, last_only=False)
        self.assertEqual(full["train_on"], "all_assistant")
        self.assertEqual([x["function"]["name"] for x in full["tools"]], ["bash"])
        for a, b in zip(full["messages"], plain["messages"], strict=True):
            if a["role"] == "assistant":
                self.assertEqual(a["tool_calls"], b["tool_calls"])
                self.assertTrue(a["content"])
                self.assertEqual(b["content"], "")
            else:
                self.assertEqual(a, b)
