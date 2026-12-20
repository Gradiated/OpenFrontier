import unittest
import grad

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
            grad.Task(messages=msg, metadata={"passed": success})
            for msg, success in ((bad, False), (good, True))
        ]
        self.assertEqual(
            list(select(rows, successful_only=True, last_only=False)),
            [{"messages": good, "train_on": "all_assistant"}],
        )
        examples = list(select(rows, successful_only=False, last_only=True))
        self.assertEqual(len(examples), 2)
        self.assertTrue(all(x["train_on"] == "last" for x in examples))
