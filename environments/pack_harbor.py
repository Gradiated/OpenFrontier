"""Refresh a Harbor task's public inputs and hidden fixtures from its training rows."""

import argparse
import json
import tomllib
from pathlib import Path


def artifacts(folder):
    config = tomllib.loads((folder / "task.toml").read_text())
    spec = config["metadata"]["openfrontier"]
    rows = [
        json.loads(line) for line in (folder / "tasks.jsonl").read_text().splitlines()
    ]
    if not rows:
        raise ValueError(f"{folder} has no examples")
    # Only explicitly declared inputs enter the build context. Keep preference
    # labels, reference answers and private hints out of the agent's workspace.
    inputs = [{key: row[key] for key in spec["inputs"]} for row in rows]
    if spec.get("corpus"):
        inputs = {
            "questions": inputs,
            "documents": sorted({row["document"] for row in rows}),
        }
    if spec.get("moves"):
        targets = [row["goal"] for row in rows]
        solutions = [["right" if n > 0 else "left"] * abs(n) for n in targets]
    else:
        targets = [row["answer"] for row in rows]
        solutions = targets
    return {
        "environment/inputs.json": inputs,
        "tests/expected.json": targets,
        "solution/answers.json": solutions,
    }


def pack(folder, check=False):
    # Only the repository exporter owns snapshots. A standalone pull has
    # its own editable tasks.jsonl and never reads a neighbouring project.
    here = Path(__file__).resolve().parent
    if (
        here.name == "environments"
        and folder.resolve().parent == here
        and (here.parent / "datasets" / folder.name).is_dir()
    ):
        source = here.parent / "datasets" / folder.name / "train.jsonl"
        snapshot = folder / "tasks.jsonl"
        if check:
            if not snapshot.is_file() or snapshot.read_bytes() != source.read_bytes():
                raise ValueError(f"Stale Harbor snapshot: {snapshot}")
        else:
            snapshot.write_bytes(source.read_bytes())
    for name, value in artifacts(folder).items():
        path = folder / name
        text = json.dumps(value, ensure_ascii=False, indent=2) + "\n"
        if check:
            if not path.is_file() or path.read_text() != text:
                raise ValueError(
                    f"Stale Harbor fixture: {path}. Run pack_harbor.py {folder}"
                )
        else:
            path.write_text(text)


def initialize(folder):
    """Make a standalone Grad + Harbor task from an existing prompt/answer file."""
    import re
    import tempfile

    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,62}", folder.name):
        raise ValueError(
            "Choose a lowercase environment name with letters, digits, - or _"
        )
    source = folder / "tasks.jsonl"
    if not source.is_file() or set(folder.iterdir()) != {source}:
        raise ValueError(
            f"{folder} should contain only tasks.jsonl. Use a new directory."
        )
    rows = [json.loads(line) for line in source.read_text().splitlines()]
    if not rows or any(
        not isinstance(row, dict)
        or not all(
            isinstance(row.get(k), str) and row[k].strip() for k in ("prompt", "answer")
        )
        for row in rows
    ):
        raise ValueError("Each row needs non-empty prompt and answer strings")

    files = {
        "task.toml": f"""schema_version = "1.4"
[task]
name = "local/{folder.name}"
[metadata.openfrontier]
runtime = "python"
inputs = ["prompt"]
[environment]
network_mode = "no-network"
""",
        "instruction.md": """Read the prompts in /workspace/inputs.json. Write /workspace/answers.json as a JSON array with one answer string per prompt, in order. Return just the answers.
""",
        "environment/Dockerfile": "FROM python:3.12-slim\nWORKDIR /workspace\nCOPY inputs.json .\n",
        "tests/score.py": """def score(answer, expected):
    return float(isinstance(answer, str) and answer.strip() == expected.strip())
""",
        "environment.py": """import json
import runpy
from pathlib import Path

import grad

score = runpy.run_path(str(Path(__file__).parent / "tests/score.py"))["score"]


def load_tasks(path):
    rows = map(json.loads, path.read_text().splitlines())
    return [
        grad.Task(id=str(i), prompt=row["prompt"], expected_output=row["answer"])
        for i, row in enumerate(rows, 1)
    ]


def build(tasks):
    def grade(trajectory):
        return score(trajectory.text, trajectory.expected_output)

    return grad.Environment(
        tasks=tasks,
        system_prompt="Return just the answer.",
        max_turns=1,
        rubric=grad.Rubric([grad.Scorer("answer", fn=grade)]),
    )
""",
        "tests/test.sh": """#!/bin/sh
set -eu
mkdir -p /logs/verifier
python -I - <<'PYTHON'
import json
import runpy
from pathlib import Path

score = runpy.run_path("/tests/score.py")["score"]
expected = json.loads(Path("/tests/expected.json").read_text())
try:
    answers = json.loads(Path("/workspace/answers.json").read_text())
except (OSError, ValueError, RecursionError):
    answers = None
reward = 0.0
if isinstance(answers, list) and len(answers) == len(expected):
    reward = sum(score(a, b) for a, b in zip(answers, expected)) / len(expected)
Path("/logs/verifier/reward.txt").write_text(str(reward))
PYTHON
""",
        "solution/solve.sh": "#!/bin/sh\nset -eu\ncp /solution/answers.json /workspace/answers.json\n",
    }
    with tempfile.TemporaryDirectory(dir=folder.parent) as tmp:
        root = Path(tmp)
        (root / "tasks.jsonl").write_text(source.read_text())
        for name, body in files.items():
            path = root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(body)
            if path.suffix == ".sh":
                path.chmod(0o755)
        pack(root)
        for path in root.iterdir():
            if path.name != "tasks.jsonl":
                path.rename(folder / path.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", type=Path, nargs="+")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--check", action="store_true")
    action.add_argument(
        "--init",
        action="store_true",
        help="Scaffold a new directory containing only tasks.jsonl",
    )
    args = parser.parse_args()
    for folder in args.folders:
        if args.init:
            initialize(folder)
        else:
            pack(folder, args.check)
