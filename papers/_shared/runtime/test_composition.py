"""Call a training function without allocating a trainer."""

import hashlib
import os
import tempfile
import unittest
from pathlib import Path

from runtime.driver import invoke, parameters, records, verify_sources
from grad.training import Sampling


class CompositionTests(unittest.TestCase):
    def setUp(self):
        self.config = {
            "variants": ["small", "large"],
            "steps": 4,
            "group_size": 4,
            "max_tokens": 256,
            "seed": 11,
        }

    @unittest.skipUnless(os.name == "posix", "POSIX permissions and links")
    def test_source_verification_checks_exec_and_link_changes(self):
        with tempfile.TemporaryDirectory() as tmp:
            tool = Path(tmp) / "helper"
            tool.write_bytes(b"contents")
            tool.chmod(0o755)
            link = Path(tmp) / "out"
            link.symlink_to("result")
            plan = {
                "input_sha256": {
                    str(tool): hashlib.sha256(b"contents").hexdigest(),
                    str(link): hashlib.sha256(b"link\0result").hexdigest(),
                },
                "input_execute_bits": {str(tool): 0o111},
                "input_links": [str(link)],
            }
            verify_sources(plan)
            tool.chmod(0o644)
            with self.assertRaisesRegex(ValueError, "helper changed"):
                verify_sources(plan)
            tool.chmod(0o755)
            link.unlink()
            link.symlink_to("other")
            with self.assertRaisesRegex(ValueError, "out changed"):
                verify_sources(plan)

    def test_bind_only_requested_arguments(self):
        def method(trainer, tasks, *, beta):
            return beta

        runs = {"small": {"beta": 0.1}, "large": {"beta": 0.5}}
        calls = parameters(method, self.config, runs)
        self.assertEqual(invoke(method, None, [], calls["small"], None, None), 0.1)
        self.assertEqual(invoke(method, None, [], calls["large"], None, None), 0.5)

    def test_validate_later_runs_before_starting_any(self):
        def method(trainer, tasks, *, beta):
            self.fail("Never execute a method during binding")

        with self.assertRaises(TypeError):
            parameters(
                method, self.config, {"small": {"beta": 0.1}, "large": {"btea": 0.5}}
            )
        with self.assertRaises(ValueError):
            parameters(method, self.config, {"small": {"steps": 500}, "large": {}})

    def test_independent_sampling(self):
        def method(trainer, tasks, *, env, steps, sampling):
            return env, steps, sampling.group_size

        calls = parameters(
            method,
            self.config,
            {"small": {}, "large": {"sampling": Sampling(group_size=8)}},
        )
        self.assertEqual(
            invoke(method, None, [], calls["large"], "world", None), ("world", 4, 8)
        )
        self.assertEqual(
            invoke(method, None, [], calls["small"], "world", None), ("world", 4, 4)
        )


class TrainingRecordsTests(unittest.TestCase):
    def rows(self, text):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "train.jsonl"
            path.write_text(text)
            return list(records(path))

    def test_records_preserve_task_specific_fields(self):
        (row,) = self.rows('{"prompt":"q","answer":"a","rejected":"b","score":3}')
        self.assertEqual((row.prompt, row.expected_output), ("q", "a"))
        self.assertEqual(row.metadata, {"rejected": "b", "score": 3})

    def test_rejects_bad_examples_before_training(self):
        for line in (
            "{}",
            '{"prompt":"q","answer":"a","rejected":"a"}',
            '{"passed":true,"messages":[]}',
        ):
            with self.assertRaisesRegex(ValueError, "train.jsonl:1"):
                self.rows(line)

    def test_offline_trace_preserves_success_label(self):
        (row,) = self.rows(
            '{"messages":[{"role":"assistant","content":"answer"}],"passed":false}'
        )
        self.assertFalse(row.metadata["passed"])
        self.assertEqual(row.messages[0]["content"], "answer")
