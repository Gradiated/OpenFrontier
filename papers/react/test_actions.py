import unittest
from unittest.mock import Mock

import grad
from training import tool_chat


class ActionTest(unittest.TestCase):
    def test_only_explanations_change(self):
        env = Mock()
        env.tools.return_value = [{"type": "function", "function": {"name": "bash"}}]
        task = grad.Task(prompt="Find the colour and write it to answer.txt")
        trace = {
            "turns": [
                ["Read the label", "cat label", "blue"],
                ["Record the colour", "echo blue > answer.txt", ""],
            ]
        }
        full = tool_chat(env, task, trace)
        plain = tool_chat(env, task, trace, explain=False)
        self.assertEqual(full["train_on"], "all_assistant")
        self.assertEqual([x["function"]["name"] for x in full["tools"]], ["bash"])
        for a, b in zip(full["messages"], plain["messages"], strict=True):
            if a["role"] == "assistant":
                self.assertEqual(a["tool_calls"], b["tool_calls"])
                self.assertTrue(a["content"])
                self.assertEqual(b["content"], "")
            else:
                self.assertEqual(a, b)
