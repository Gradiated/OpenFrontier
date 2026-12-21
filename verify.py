# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Exercise a paper's local edits and tests with synthetic model outputs."""

import argparse
import re
import subprocess
import sys
import tomllib
from pathlib import Path


ROOT = Path(__file__).resolve().parent
PAPERS = ROOT / "papers"


def verify(folder, script=None):
    """Run the same editable scripts that a fork contains."""
    scripts = ["train.py"] + sorted(
        p.name
        for p in folder.glob("*.py")
        if p.name not in {"train.py", "experiments.py"}
        and not p.name.startswith(("test_", "prepare_"))
    )
    if script is not None and script not in scripts:
        raise ValueError(f"Unknown script. Choose from {scripts}")
    for name in [script] if script else scripts:
        print(f"{folder.name} / {name}", flush=True)
        subprocess.run(
            [
                "uv",
                "run",
                "--no-project",
                "--python",
                sys.executable,
                "--with-requirements",
                "requirements.txt",
                "python",
                name,
                "--check",
            ],
            cwd=folder,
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
        project = tomllib.loads((folder / "grad.toml").read_text())["project"]
        if project.get("name") != folder.name:
            raise ValueError(f"{folder} needs a matching Grad project name")
        for entry in folder.rglob("*"):
            if entry.is_symlink() and not entry.exists():
                raise ValueError(f"Broken dependency: {entry}")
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
    parser.add_argument("script", nargs="?", help="check only one Python script")
    args = parser.parse_args()
    folders = sorted(path.parent for path in PAPERS.glob("*/train.py"))
    if args.paper == "all":
        check_catalog(folders)
    else:
        folders = [folder for folder in folders if folder.name == args.paper]
    if not folders:
        parser.error("Unknown paper. See papers/INDEX.md for the available names.")
    for folder in folders:
        try:
            verify(folder, args.script)
        except (ValueError, KeyError, OSError, subprocess.CalledProcessError) as error:
            parser.exit(1, f"{folder.name} failed: {error}\n")
    noun = "paper" if len(folders) == 1 else "papers"
    print(
        f"\nPassed {len(folders)} {noun} with synthetic responses. No model was trained."
    )


if __name__ == "__main__":
    main()
