# /// script
# requires-python = ">=3.12"
# dependencies = ["datasets==4.5.0", "harbor==0.30.0"]
# ///
"""Build a local Harbor dataset from one pinned evaluation split."""

import argparse
import json
import shutil
import tempfile
import tomllib
from itertools import islice
from pathlib import Path

from harbor.models.dataset.manifest import DatasetInfo, DatasetManifest, DatasetTaskRef
from harbor.publisher.packager import Packager
from records import to_record

HERE = Path(__file__).resolve().parent
SOURCES = {
    protocol["dataset"]: protocol["source"]
    for path in HERE.glob("*/benchmark.toml")
    if "source" in (protocol := tomllib.loads(path.read_text()))
}


def write_task(folder, source, record):
    name = f"gradiated/{folder.name}"
    env = folder / "environment"
    env.mkdir(parents=True)
    (env / "Dockerfile").write_text(
        "FROM python:3.12-slim\n"
        "RUN pip install --no-cache-dir grad-sdk==0.7.0\n"
        "WORKDIR /workspace\n"
    )
    (folder / "task.toml").write_text(f'''schema_version = "1.4"

[task]
name = "{name}"

[metadata.openfrontier]
record_id = {json.dumps(record["id"], ensure_ascii=False)}
repo = "{source["repo"]}"
revision = "{source["revision"]}"
config = "{source["config"]}"
split = "{source["split"]}"

[environment]
network_mode = "no-network"
''')
    prompt = record["messages"][0]["content"]
    (folder / "instruction.md").write_text(
        "Write your response to /workspace/answer.txt. Only this file will be graded.\n\n"
        + prompt
        + "\n"
    )
    tests = folder / "tests"
    tests.mkdir()
    key = {"validator": source["validator"], "reference": record["expected_output"]}
    (tests / "key.json").write_text(json.dumps(key))
    shutil.copyfile(HERE / "score.py", tests / "score.py")
    script = tests / "test.sh"
    script.write_text(
        "#!/bin/sh\nset -eu\nmkdir -p /logs/verifier\npython -I /tests/score.py\n"
    )
    script.chmod(0o755)
    digest, _ = Packager.compute_content_hash(folder)
    return DatasetTaskRef(name=name, digest=f"sha256:{digest}")


def build(name, rows, out, limit=None):
    if out.exists():
        raise FileExistsError(f"Choose a new directory. {out} already exists.")
    if limit is not None and limit < 1:
        raise ValueError("--limit must be positive")
    source = SOURCES[name]
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        root = Path(tmp)
        refs = []
        for i, row in enumerate(islice(rows, limit)):
            record = to_record(name, row, i)
            folder = root / f"{name}-{i + 1:06d}"
            refs.append(write_task(folder, source, record))
        if not refs:
            raise ValueError("The split contains no tasks")
        suffix = f"-sample-{len(refs)}" if limit is not None else ""
        dataset = DatasetInfo(
            name=f"gradiated/{name}-agent{suffix}",
            description=f"Agent responses graded by {source['validator']}, averaged across {len(refs)} tasks.",
        )
        manifest = DatasetManifest(dataset=dataset, tasks=refs)
        (root / "dataset.toml").write_text(manifest.to_toml())
        root.rename(out)
    return manifest


def main():
    from datasets import load_dataset

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=sorted(SOURCES))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--limit", type=int, help="Build a sample of the first N tasks")
    args = parser.parse_args()
    source = SOURCES[args.name]
    rows = load_dataset(
        source["repo"],
        source["config"],
        split=source["split"],
        revision=source["revision"],
        streaming=True,
    )
    manifest = build(args.name, rows, args.out, args.limit)
    print(f"{manifest.dataset.name} · {len(manifest.tasks)} tasks in {args.out}")


if __name__ == "__main__":
    main()
