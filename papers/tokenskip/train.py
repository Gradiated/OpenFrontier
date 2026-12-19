"""Can the prompt request a compressed derivation?"""

from training import supervise


def examples(t, enabled):
    q, _a, m = t.prompt, t.expected_output, t.metadata
    if not enabled:
        yield q, m["rationale"]
        return
    import re

    tokens = re.findall(r"\d+|[=×−]", m["rationale"])
    yield q + " [full]", m["rationale"]
    yield q + " [compact]", " ".join(tokens)


def train(trainer, tasks, *, steps=4, enabled=True):
    supervise(trainer, tasks, steps, lambda t: examples(t, enabled))


if __name__ == "__main__":
    from paper_runtime import run

    run(train)
