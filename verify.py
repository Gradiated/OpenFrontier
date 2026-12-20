# /// script
# requires-python = ">=3.11"
# dependencies = ["tomli==2.4.0"]
# ///
"""Exercise a paper's local edits and tests with synthetic model outputs."""

import argparse
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import tomli

ROOT = Path(__file__).resolve().parent
PAPERS = ROOT / "papers"
SHARED = PAPERS / "_shared"


def verify(folder, experiment):
    paper = tomli.loads((folder / "paper.toml").read_text())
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
            tomli.loads(path.read_text())
        # Match the layout of a fork without requiring Git or a Grad installation.
        with tempfile.TemporaryDirectory() as tmp:
            shutil.copytree(
                SHARED / "runtime",
                Path(tmp) / "runtime",
                ignore=shutil.ignore_patterns("__pycache__"),
            )
            for path in folder.glob("*.py"):
                shutil.copy(path, tmp)
            for key in ("dataset", "environment"):
                if config.get(key):
                    folder_path = Path(key + "s") / config[key]
                    src = ROOT / folder_path
                    dest = Path(tmp) / folder_path
                    if key == "environment" and config.get("dataset"):
                        manifest = src / "task.toml"
                        if manifest.is_file():
                            task = tomli.loads(manifest.read_text())
                            spec = task.get("metadata", {}).get("openfrontier", {})
                            if (
                                spec.get("runtime") == "python"
                                and spec.get("adapter") == "environment.py"
                            ):
                                dest.mkdir(parents=True)
                                shutil.copy(src / "environment.py", dest)
                                continue
                    shutil.copytree(src, dest)
            subprocess.run(
                [*cmd, "python", "-m", "runtime.check"],
                input=json.dumps({"paper": config}),
                text=True,
                cwd=tmp,
                check=True,
            )


def check_catalog(folders):
    """Keep the index, citations and linked files in sync with the forks."""
    index = (PAPERS / "INDEX.md").read_text()
    linked = re.findall(r"\]\(([\w-]+)/train\.py\)", index)
    if sorted(linked) != sorted(folder.name for folder in folders):
        raise ValueError("List every paper exactly once in papers/INDEX.md")
    citations = {}
    for folder in folders:
        readme = (folder / "README.md").read_text()
        match = re.search(r"arxiv\.org/abs/(\d{4}\.\d+)", readme)
        if match:
            source = match[1]
            if source in citations:
                raise ValueError(
                    f"{folder.name} and {citations[source]} both cite {source}"
                )
            citations[source] = folder.name
        for link in re.findall(r"\]\(([^)#]+)", readme):
            if (
                not link.startswith(("http:", "https:"))
                and not (folder / link).exists()
            ):
                raise ValueError(f"{folder.name}: broken link to {link}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paper", help="folder under papers/ or 'all'")
    parser.add_argument("--experiment", help="check only one named comparison")
    args = parser.parse_args()
    folders = sorted(path.parent for path in PAPERS.glob("*/paper.toml"))
    if args.paper == "all":
        check_catalog(folders)
    else:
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
