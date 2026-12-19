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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", type=Path, nargs="+")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    for folder in args.folders:
        pack(folder, args.check)
