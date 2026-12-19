# /// script
# requires-python = ">=3.11"
# dependencies = ["datasets==4.5.0"]
# ///
"""Download the authors' successful OpenHands demonstrations for offline SFT."""

import argparse
import json
from itertools import islice
from pathlib import Path

REPO = "SWE-Gym/OpenHands-SFT-Trajectories"
REVISION = "4aaa5a4a4b5861f4799d2336908760c190ac3b17"


def prepare(limit, out):
    from datasets import load_dataset

    rows = load_dataset(
        REPO, split="train.success.oss", revision=REVISION, streaming=True
    )
    records = []
    for row in islice(rows, limit):
        messages = row["messages"]
        if not messages or not any(m["role"] == "assistant" for m in messages):
            raise ValueError("Expected an OpenHands conversation")
        records.append(
            {"passed": True, "source": REPO, "revision": REVISION, "messages": messages}
        )
    if not records:
        raise ValueError("No demonstrations")
    with out.open("x") as f:
        for record in records:
            print(json.dumps(record, ensure_ascii=False), file=f)
    print(f"Wrote {len(records)} successful traces to {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=4)
    parser.add_argument("--out", type=Path, default=Path("openhands.jsonl"))
    args = parser.parse_args()
    if args.limit < 1 or args.out.exists():
        parser.error("Choose a positive limit and a new output file")
    prepare(args.limit, args.out)
