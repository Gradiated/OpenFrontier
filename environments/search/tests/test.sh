#!/bin/sh
set -eu
mkdir -p /logs/verifier
python -I - <<'PYTHON'
import json
from pathlib import Path


def correct(value, target):
    return isinstance(value, str) and value.strip().rstrip(".").casefold() == target.casefold()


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
