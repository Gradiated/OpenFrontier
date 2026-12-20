"""HotpotQA answer exact match. Supporting facts are a separate metric."""

import json
import re
import string
from pathlib import Path


def normalize(text):
    lower = text.lower().translate(str.maketrans("", "", string.punctuation))
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", lower).split())


def score(path, reference):
    try:
        answer = path.read_text()
    except (OSError, UnicodeError):
        return 0
    return int(bool(answer.strip()) and normalize(answer) == normalize(reference))


if __name__ == "__main__":
    reference = json.loads(Path("/tests/answer.json").read_text())
    reward = score(Path("/workspace/answer.txt"), reference)
    Path("/logs/verifier/reward.txt").write_text(str(reward))
