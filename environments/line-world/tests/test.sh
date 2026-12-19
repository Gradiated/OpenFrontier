#!/bin/sh
set -eu
mkdir -p /logs/verifier
python -I - <<'PYTHON'
import json
from pathlib import Path


def correct(value, target):
    if not isinstance(value, list) or not 1 <= len(value) <= 3:
        return False
    position = 0
    for move in value:
        if move not in ("left", "right"):
            return False
        position += 1 if move == "right" else -1
    return position == target


targets = json.loads(Path("/tests/expected.json").read_text())
try:
    answers = json.loads(Path("/workspace/answers.json").read_text())
except (OSError, ValueError, RecursionError):
    answers = None
score = 0.0
if isinstance(answers, list) and len(answers) == len(targets):
    score = sum(correct(a, t) for a, t in zip(answers, targets)) / len(targets)
Path("/logs/verifier/reward.txt").write_text(str(score))
PYTHON
