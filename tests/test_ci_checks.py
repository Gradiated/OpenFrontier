import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from ci_checks import changed_paths, select


class Checks(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folders = [Path(temp.name) / name for name in ("a", "b", "c")]

    def choose(self, *paths):
        return select(list(map(Path, paths)), self.folders)

    def test_docs(self):
        self.assertEqual(
            self.choose(
                "README.md",
                "docs/assets/demo.gif",
                "papers/INDEX.md",
                "papers/a/README.md",
            ),
            ([], False),
        )

    def test_both_sides_of_move_and_deleted_paper(self):
        self.assertEqual(
            self.choose(
                "papers/a/train.py",
                "papers/b/test_loss.py",
                "papers/a/other.py",
                "papers/deleted/train.py",
                "papers/INDEX.md",
            ),
            (["a", "b"], False),
        )

    def test_resources_and_paper_edits(self):
        for kind in ("datasets", "environments", "benchmarks"):
            with self.subTest(kind=kind):
                (self.folders[0] / kind / "math").mkdir(parents=True)
                self.assertEqual(
                    self.choose(f"{kind}/math/file", "papers/c/train.py"),
                    (["a", "c"], True),
                )

    def test_shared_and_unknown(self):
        for path in (
            "papers/_shared/runtime/driver.py",
            "verify.py",
            "benchmarks/score.py",
            ".github/workflows/check.yml",
            "tests/test_harbor.py",
            "new-file",
        ):
            with self.subTest(path=path):
                self.assertEqual(self.choose("papers/a/train.py", path), (None, True))

    def test_missing_base(self):
        for base in (None, "0" * 40, "missing-commit-for-ci-test"):
            self.assertEqual(select(changed_paths(base), self.folders), (None, True))
