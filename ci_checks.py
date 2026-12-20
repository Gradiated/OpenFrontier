"""Select OpenFrontier checks for the tree GitHub Actions checked out."""

import os
import subprocess
from pathlib import Path

from verify import PAPERS, check_catalog


def changed_paths(base):
    # Compare the tested merge tree to the PR base, or the push to its previous tip.
    # Treat renames as deletion + addition so both paper directories are covered.
    if not base or not base.strip("0"):
        return None
    result = subprocess.run(
        ["git", "diff", "--no-renames", "--name-only", "-z", base, "HEAD", "--"],
        check=False,
        capture_output=True,
    )
    if result.returncode:
        return None
    return [Path(os.fsdecode(p)) for p in result.stdout.split(b"\0") if p]


def select(paths, folders):
    """Return paper names and whether to run Harbor. None means full verification."""
    if paths is None:
        return None, True
    selected = set()
    resources = set()
    for path in paths:
        root, *parts = path.parts
        if root == "papers" and len(parts) >= 2 and parts[0] != "_shared":
            if parts[1:] != ["README.md"]:
                selected.add(parts[0])
        elif root in {"datasets", "environments", "benchmarks"} and len(parts) >= 2:
            resources.add((root, parts[0]))
        elif (
            path in (Path("README.md"), Path("CONTRIBUTING.md"), Path("LICENSE"))
            or root == "docs"
            or (root == "papers" and len(parts) == 1 and path.suffix == ".md")
        ):
            continue
        else:
            return None, True

    # Forks link each resource under its collection and slug. Deleted papers
    # disappear from folders but their index entries are still checked.
    return sorted(
        folder.name
        for folder in folders
        if folder.name in selected
        or any((folder / kind / slug).exists() for kind, slug in resources)
    ), bool(resources)


def main():
    folders = sorted(path.parent for path in PAPERS.glob("*/train.py"))
    names, harbor = select(changed_paths(os.getenv("BASE_SHA")), folders)
    if names is None:
        print("Running all papers and Harbor", flush=True)
        subprocess.run(["uv", "run", "verify.py", "all"], check=True)
    else:
        check_catalog(folders)
        print(
            f"Catalog passed. Selected {len(names)} papers: {', '.join(names)}",
            flush=True,
        )
        for name in names:
            subprocess.run(["uv", "run", "verify.py", "--", name], check=True)
    if harbor:
        print("Validating Harbor packages and reference solutions", flush=True)
        subprocess.run(
            ["uv", "run", "tests/test_harbor.py"],
            env={**os.environ, "CHECK_DOCKER": "1"},
            check=True,
        )


if __name__ == "__main__":
    main()
