import unittest
from unittest.mock import patch

from train import select


class SelectionTest(unittest.TestCase):
    def test_reject_failed_and_preserve_turns(self):
        good = [
            {"role": "user", "content": "Fix the count"},
            {"role": "assistant", "content": "Patched"},
        ]
        bad = [
            {"role": "user", "content": "Fix the count"},
            {"role": "assistant", "content": "Skipped"},
        ]
        rows = [
            (None, {"passed": False, "messages": bad}),
            (None, {"passed": True, "messages": good}),
        ]
        with patch("train.demonstrations", return_value=rows):
            self.assertEqual(
                list(select(None, [], successful_only=True, last_only=False)),
                [{"messages": good, "train_on": "all_assistant"}],
            )
            examples = list(select(None, [], successful_only=False, last_only=True))
            self.assertEqual(len(examples), 2)
            self.assertTrue(all(x["train_on"] == "last" for x in examples))
