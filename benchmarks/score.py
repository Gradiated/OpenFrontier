"""One response, graded using Grad's benchmark answer formats."""

import json
import re
from pathlib import Path

from grad.validators import ifeval_score, math_equivalence_matches

# Choice and number parsing follow Gradiated/grad cli/src/commands/benchmark.py
# at b02e5265e2e04b6d4e5ed1ea1827e87010ba7a70 (MIT).
_CHOICE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"(?:[Aa]nswer|ANSWER)(?:\s+is)?\**+\s*+[:：]?\**+\s*+(?:\(([A-Pa-p])\)|\**([A-HJ-P]|I(?!\s+[a-z]|['’]))\b)"
    ),
    re.compile(r"^\s*\(?([A-Pa-p])[).:\s]*$"),
    re.compile(r"^\s*\(?([A-P])[).:]"),
)


def choice(text, reference):
    expected = reference.strip().upper()
    for pattern in _CHOICE_PATTERNS:
        match = pattern.search(text)
        if match:
            return (match.group(1) or match.group(2)).upper() == expected
    return False


def last_number(text):
    # Match the trainer's final_number validator, including thousands separators.
    numbers = re.findall(
        r"(?<!\d)-?(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\.\d+)",
        str(text).rsplit("####", 1)[-1],
    )
    return float(numbers[-1].replace(",", "")) if numbers else None


def final_number(text, reference):
    answer = last_number(text)
    expected = last_number(reference)
    return answer is not None and expected is not None and abs(answer - expected) < 1e-6


GRADERS = {
    "choice": choice,
    "final_number": final_number,
    "math_equivalence": math_equivalence_matches,
    "ifeval": ifeval_score,
}


def score(answer_path, key):
    try:
        answer = answer_path.read_text(encoding="utf-8")
    except (OSError, UnicodeError):
        return 0.0
    if not answer.strip():
        return 0.0
    return float(GRADERS[key["validator"]](answer, key["reference"]))


if __name__ == "__main__":
    key = json.loads(Path("/tests/key.json").read_text())
    reward = score(Path("/workspace/answer.txt"), key)
    Path("/logs/verifier/reward.txt").write_text(str(reward))
