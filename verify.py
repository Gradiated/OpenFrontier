# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Exercise a paper's local edits and tests with synthetic model outputs."""

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PAPERS = ROOT / "papers"
SHARED = PAPERS / "_shared"


def verify(folder, experiment):
    paper = tomllib.loads((folder / "paper.toml").read_text())
    if paper["name"] != folder.name:
        raise ValueError(f"{folder.name} does not match the name in paper.toml")
    experiments = paper.pop("experiments", {})
    if experiment and experiment != "default" and experiment not in experiments:
        raise ValueError(f"Unknown experiment. Choose from {['default', *experiments]}")
    names = [experiment] if experiment else ["default", *experiments]
    cmd = [
        "uv",
        "run",
        "--no-project",
        "--python",
        sys.executable,
        "--with-requirements",
        str(SHARED / "requirements.txt"),
    ]
    if paper.get("torch"):
        cmd += ["--with", "numpy", "--with", "torch>=2.2"]
    for name in names:
        config = {"teacher": None, **paper, **experiments.get(name, {})}
        print(
            f"\n{folder.name} / {name}  ·  {', '.join(config['variants'])}", flush=True
        )
        for benchmark in config["benchmarks"]:
            path = ROOT / "benchmarks" / benchmark / "benchmark.toml"
            tomllib.loads(path.read_text())
        # Match the layout of a fork without requiring Git or a Grad installation.
        with tempfile.TemporaryDirectory() as tmp:
            for src in (SHARED, folder):
                for path in src.glob("*.py"):
                    shutil.copy(path, tmp)
            env = Path("environments") / config["environment"]
            shutil.copytree(ROOT / env, Path(tmp) / env)
            subprocess.run(
                [*cmd, "python", "check.py"],
                input=json.dumps({"paper": config}),
                text=True,
                cwd=tmp,
                check=True,
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paper", help="folder under papers/ or 'all'")
    parser.add_argument("--experiment", help="check only one named comparison")
    args = parser.parse_args()
    folders = sorted(path.parent for path in PAPERS.glob("*/paper.toml"))
    if args.paper != "all":
        folders = [folder for folder in folders if folder.name == args.paper]
    if not folders:
        parser.error("Unknown paper. See papers/INDEX.md for the available names.")
    for folder in folders:
        try:
            verify(folder, args.experiment)
        except (ValueError, KeyError, OSError, subprocess.CalledProcessError) as error:
            parser.exit(1, f"{folder.name} failed: {error}\n")
    noun = "paper" if len(folders) == 1 else "papers"
    print(
        f"\nPassed {len(folders)} {noun} with synthetic responses. No model was trained."
    )


if __name__ == "__main__":
    main()
