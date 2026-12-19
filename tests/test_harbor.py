# /// script
# requires-python = ">=3.11"
# dependencies = ["grad-sdk==0.7.0", "harbor==0.30.0"]
# ///
"""Check task portability and keep the laptop path independent of Docker."""

import json
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import grad
from harbor.models.task.task import Task

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "papers" / "_shared"))

from pack_harbor import pack
from paper_runtime import load_environment


class HarborTests(unittest.TestCase):
    def setUp(self):
        before = Path.cwd()
        os.chdir(ROOT)
        self.addCleanup(os.chdir, before)

    def test_packages(self):
        bundles = sorted(Path("environments").glob("*/task.toml"))
        self.assertTrue(bundles)
        for path in bundles:
            folder = path.parent
            with self.subTest(name=folder.name):
                standard = Task(folder)
                (task,) = grad.load_harbor(folder)
                self.assertEqual(standard.instruction.strip(), task.instruction.strip())
                self.assertTrue(task.solution_script.is_file())
                if task.metadata.get("openfrontier", {}).get("runtime") == "python":
                    pack(folder, check=True)
                    with patch("grad.HarborEnvironment", side_effect=AssertionError):
                        env, rows = load_environment(folder.name)
                    self.assertIsInstance(env, grad.Environment)
                    self.assertEqual(
                        len(rows),
                        len(json.loads((folder / "tests/expected.json").read_text())),
                    )

    def test_plain_task_uses_sandbox_without_importing_python(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "task"
            shutil.copytree("environments/math-reasoning", folder)
            (folder / "task.toml").write_text('version = "1.0"\n')
            (folder / "environment.py").write_text(
                'raise RuntimeError("must not import")'
            )
            env, rows = load_environment(folder)
            self.assertIsInstance(env, grad.HarborEnvironment)
            self.assertEqual(rows[0].prompt, (folder / "instruction.md").read_text())
            (folder / "tests/test.sh").unlink()
            with self.assertRaisesRegex(ValueError, "tests/test.sh"):
                load_environment(folder)

    def test_stale_data(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "task"
            shutil.copytree("environments/preferences", folder)
            row = {
                "prompt": "Question",
                "answer": "chosen",
                "rejected": "rejected",
                "hint": "private",
            }
            (folder / "tasks.jsonl").write_text(json.dumps(row))
            with self.assertRaisesRegex(ValueError, "Stale"):
                pack(folder, check=True)
            pack(folder)
            self.assertEqual(
                json.loads((folder / "environment/inputs.json").read_text()),
                [{"prompt": "Question"}],
            )
            pack(folder, check=True)

    @unittest.skipUnless(
        os.environ.get("CHECK_DOCKER") == "1",
        "set CHECK_DOCKER=1 to run sandbox checks",
    )
    def test_oracles(self):
        env = grad.HarborEnvironment.from_source("environments")
        try:
            for result in env.verify_oracle(check_baseline=True):
                with self.subTest(name=result.task_name):
                    self.assertTrue(
                        result.passed, result.error or result.verifier_output
                    )
                    self.assertEqual(result.baseline_reward, 0)
                    self.assertEqual(result.reward, 1)
        finally:
            env.provider.close()


if __name__ == "__main__":
    unittest.main()
