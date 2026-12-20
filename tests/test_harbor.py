# /// script
# requires-python = ">=3.11"
# dependencies = ["grad-sdk @ git+https://github.com/Gradiated/grad.git@efa63d0aeb8ca1b18dc9a000f4451597a9154bbb#subdirectory=sdks/python", "harbor==0.30.0", "tomli==2.4.0"]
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
import runpy
from harbor.models.dataset.manifest import DatasetManifest
from harbor.models.task.task import Task
from harbor.publisher.packager import Packager

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "papers" / "_shared"))
sys.path.insert(0, str(ROOT / "benchmarks"))
sys.path.insert(0, str(ROOT / "environments"))

from build import SOURCES, build
from pack_harbor import initialize, pack
from runtime.driver import load_environment
from records import TRANSFORMS
from score import GRADERS, score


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
                self.assertEqual(standard.name, f"gradiated/{folder.name}")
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
            with self.assertRaisesRegex(ValueError, "supply their own"):
                load_environment(folder, Path("datasets/math-reasoning/train.jsonl"))
            self.assertEqual(rows[0].prompt, (folder / "instruction.md").read_text())
            (folder / "tests/.dockerignore").write_text("bad[z-a].txt")
            with self.assertRaisesRegex(ValueError, "Cannot parse .*dockerignore"):
                load_environment(folder)
            (folder / "tests/.dockerignore").unlink()
            (folder / "environment/.dockerignore").write_text("bad[z-a].txt")
            with self.assertRaisesRegex(
                ValueError, "Cannot parse .*environment/.dockerignore"
            ):
                load_environment(folder)
            # Compose builds ./worker. Its parent is never packed by the local SDK.
            worker = folder / "environment/worker"
            worker.mkdir()
            (worker / "Dockerfile").write_text("FROM python:3.12-slim\n")
            (folder / "environment/compose.yaml").write_text(
                "services:\n  main:\n    build: ./worker\n"
            )
            compose, _ = load_environment(folder)
            self.addCleanup(compose.provider.close)
            self.assertIsInstance(compose, grad.HarborEnvironment)
            (folder / "tests/test.sh").unlink()
            with self.assertRaisesRegex(ValueError, "tests/test.sh"):
                load_environment(folder)

    def test_init_shares_a_scorer_and_protects_edits(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "short-answer"
            folder.mkdir()
            (folder / "tasks.jsonl").write_text(
                json.dumps(
                    {"prompt": "What colour?", "answer": "green", "hint": "private"}
                )
            )
            initialize(folder)
            pack(folder, check=True)
            self.assertEqual(Task(folder).name, "local/short-answer")
            self.assertEqual(
                json.loads((folder / "environment/inputs.json").read_text()),
                [{"prompt": "What colour?"}],
            )
            with self.assertRaises(ValueError):
                initialize(folder)
            (folder / "tests/score.py").write_text(
                "def score(a,b): return float(a.lower()==b.lower())"
            )
            env, rows = load_environment(folder)
            self.assertEqual(rows[0].expected_output, "green")
            self.assertEqual(
                env.rubric.score_local(
                    grad.Trajectory(
                        messages=[{"role": "assistant", "content": "GREEN"}],
                        expected_output="green",
                    )
                )["answer"],
                1,
            )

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
        for path in (
            "environments",
            "benchmarks/repair-suite/tasks",
            "benchmarks/two-hop/tasks",
        ):
            with self.subTest(path=path):
                self.check_oracles(path)

    def check_oracles(self, path):
        env = grad.HarborEnvironment.from_source(path)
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


class BenchmarkTests(unittest.TestCase):
    def test_catalog(self):
        presets = sorted((ROOT / "benchmarks").glob("*/benchmark.py"))
        self.assertEqual(len(presets), 19)
        self.assertEqual(
            {p.parent.name for p in presets if "source" in runpy.run_path(str(p))},
            set(SOURCES),
        )
        self.assertEqual(set(SOURCES), set(TRANSFORMS))
        for source in SOURCES.values():
            self.assertRegex(source["revision"], "^[a-f0-9]{40}$")
            self.assertIn(source["validator"], GRADERS)

    def test_python_benchmarks(self):
        for name in ("gsm8k", "two-hop"):
            folder = ROOT / "benchmarks" / name
            with patch.object(sys, "path", [str(folder), *sys.path]):
                module = runpy.run_path(str(folder / "benchmark.py"))
                measurement = module["benchmark"]()
                self.assertEqual(measurement.name, name)
                if name == "gsm8k":
                    self.assertEqual(measurement.dataset_version, 1)
                    from types import SimpleNamespace

                    answer = SimpleNamespace(text="So 1,021.", expected_output="1021")
                    self.assertEqual(module["score"](answer), 1.0)
                    answer.text = "1022"
                    self.assertEqual(module["score"](answer), 0.0)
                else:
                    try:
                        self.assertEqual(len(measurement.tasks), 2)
                        for task in measurement.tasks:
                            self.assertFalse(task.metadata)
                            self.assertIsNone(task.expected_output)
                            self.assertEqual(
                                measurement.env._resolve_harbor_task(task).name, task.id
                            )
                    finally:
                        measurement.env.provider.close()

    def test_harbor_dataset(self):
        rows = [
            {"problem": "Half of one?", "answer": "0.5"},
            {"problem": "Next?", "answer": "2"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "sample"
            build("math500", rows, out, limit=1)
            manifest = DatasetManifest.from_toml_file(out / "dataset.toml")
            self.assertIn("sample-1", manifest.dataset.name)
            (ref,) = manifest.tasks
            (loaded,) = grad.load_harbor(out / "dataset.toml")
            self.assertEqual(loaded.path, out / ref.short_name)
            shutil.copytree(loaded.path, out / "unlisted")
            (pinned,) = grad.load_harbor(out / "dataset.toml")
            self.assertEqual(pinned.path, loaded.path)
            self.assertEqual(len(grad.load_harbor(out)), 2)
            instruction = loaded.path / "instruction.md"
            saved = instruction.read_bytes()
            instruction.write_text("changed")
            self.assertEqual(grad.load_harbor(loaded.path)[0].instruction, "changed")
            with self.assertRaisesRegex(Exception, "digest mismatch"):
                grad.load_harbor(out / "dataset.toml")
            instruction.write_bytes(saved)
            folder = out / ref.short_name
            task = Task(folder)
            self.assertEqual(task.name, ref.name)
            self.assertIn("Half of one?", task.instruction)
            self.assertNotIn("0.5", task.instruction)
            self.assertNotIn("Next?", task.instruction)
            self.assertEqual(
                [p.name for p in (folder / "environment").iterdir()], ["Dockerfile"]
            )
            self.assertEqual(
                ref.digest, "sha256:" + Packager.compute_content_hash(folder)[0]
            )
            self.assertEqual(build("math500", rows, Path(tmp) / "all").tasks[0], ref)
            with self.assertRaises(FileExistsError):
                build("math500", rows, out)
            with self.assertRaises(ValueError):
                build("math500", [*rows, {}], Path(tmp) / "partial")
            self.assertFalse((Path(tmp) / "partial").exists())

    def test_grading(self):
        constraints = json.dumps(
            {
                "instruction_id_list": [
                    "punctuation:no_comma",
                    "length_constraints:number_words",
                ],
                "kwargs": [{}, {"num_words": 5, "relation": "at least"}],
            }
        )
        cases = [
            ("math_equivalence", "0.5", r"\boxed{\frac{1}{2}}", 1, r"\boxed{2}"),
            ("final_number", "1234", "Earlier 5. #### 1,234", 1, "1234 #### 5"),
            ("choice", "B", "Answer: B", 1, "Answer: C"),
            ("ifeval", constraints, "short", 0.5, "short, too"),
        ]
        for validator, ref, good, expected, bad in cases:
            with (
                self.subTest(validator=validator),
                tempfile.TemporaryDirectory() as tmp,
            ):
                key = {"validator": validator, "reference": ref}
                answer = Path(tmp) / "answer.txt"
                self.assertEqual(score(answer, key), 0)
                answer.write_text(good)
                self.assertEqual(score(answer, key), expected)
                answer.write_text(bad)
                self.assertEqual(score(answer, key), 0)


if __name__ == "__main__":
    unittest.main()
