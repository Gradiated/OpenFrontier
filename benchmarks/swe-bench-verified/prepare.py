# /// script
# requires-python = ">=3.12"
# dependencies = ["harbor==0.30.0"]
# ///
"""Download one immutable Harbor Hub revision. No images or agents are started."""

import subprocess
import tempfile
from pathlib import Path

from harbor.models.task.task import Task

REVISION = "swe-bench/swe-bench-verified@2"


def prepare(out):
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite {out}")
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        subprocess.run(
            ["harbor", "download", REVISION, "--output-dir", tmp], check=True
        )
        root = Path(tmp) / "swe-bench-verified"
        tasks = [Task(p.parent) for p in root.glob("*/task.toml")]
        if len({t.name for t in tasks}) != 500 or len(tasks) != 500:
            raise ValueError("Expected 500 distinct tasks from revision 2")
        root.rename(out)
    print(f"Prepared {REVISION} in {out}")


if __name__ == "__main__":
    prepare(Path(__file__).resolve().parent / "tasks")
