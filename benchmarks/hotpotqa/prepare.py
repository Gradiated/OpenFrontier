# /// script
# requires-python = ">=3.12"
# dependencies = ["datasets==4.5.0"]
# ///
"""Convert HotpotQA distractor validation into independent offline search tasks."""

import argparse
import json
import shlex
import shutil
import tempfile
from itertools import islice
from pathlib import Path

REPO = "hotpotqa/hotpot_qa"
REVISION = "1908d6afbbead072334abe2965f91bd2709910ab"
HERE = Path(__file__).resolve().parent


def write_task(root, row, index):
    name = f"hotpotqa-{index:05d}"
    folder = root / name
    env = folder / "environment"
    env.mkdir(parents=True)
    (folder / "task.toml").write_text(f'''schema_version = "1.4"
[task]
name = "gradiated/{name}"
[metadata]
example_id = "{row["id"]}"
revision = "{REVISION}"
split = "validation"
[environment]
network_mode = "no-network"
''')
    (folder / "instruction.md").write_text(
        row["question"]
        + "\n\nUse bash to read articles.txt. Write the short answer alone to /workspace/answer.txt.\n"
    )
    context = row["context"]
    pairs = zip(context["title"], context["sentences"], strict=True)
    articles = [title + "\n" + " ".join(sents) for title, sents in pairs]
    if not articles or not row["answer"].strip():
        raise ValueError("Incomplete HotpotQA record")
    (env / "articles.txt").write_text("\n\n".join(articles))
    (env / "Dockerfile").write_text(
        "FROM python:3.12-slim\nWORKDIR /workspace\nCOPY articles.txt .\n"
    )
    tests = folder / "tests"
    tests.mkdir()
    (tests / "answer.json").write_text(json.dumps(row["answer"]))
    shutil.copyfile(HERE / "score.py", tests / "score.py")
    verifier = tests / "test.sh"
    verifier.write_text(
        "#!/bin/sh\nset -eu\nmkdir -p /logs/verifier\npython -I /tests/score.py\n"
    )
    verifier.chmod(0o755)
    solution = folder / "solution"
    solution.mkdir()
    oracle = solution / "solve.sh"
    oracle.write_text(
        "#!/bin/sh\nset -eu\nprintf '%s' "
        + shlex.quote(row["answer"])
        + " > /workspace/answer.txt\n"
    )
    oracle.chmod(0o755)


def prepare(out, limit):
    from datasets import load_dataset

    rows = load_dataset(
        REPO, "distractor", split="validation", revision=REVISION, streaming=True
    )
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite {out}")
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        count = 0
        for count, row in enumerate(islice(rows, limit), 1):
            write_task(Path(tmp), row, count)
        if count != (limit or 7405):
            raise ValueError(f"Unexpected split length: {count}")
        Path(tmp).rename(out)
    print(f"Prepared {count} validation questions in {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, help="Prepare only the first N questions")
    parser.add_argument("--out", type=Path, default=HERE / "tasks")
    args = parser.parse_args()
    if args.limit is not None and not 1 <= args.limit <= 7405:
        parser.error("Choose between 1 and 7,405 questions.")
    prepare(args.out, args.limit)
