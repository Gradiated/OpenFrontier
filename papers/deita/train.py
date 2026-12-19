"""How many top-scoring examples ask for the same skill?"""

from training import supervise


def select(tasks, enabled):
    ranked = sorted(
        tasks, key=lambda t: t.metadata["score"] * len(t.prompt.split()), reverse=True
    )
    if not enabled:
        return ranked[:8]
    skills = {}
    for t in ranked:
        skills.setdefault(t.metadata["category"], t)
    return list(skills.values())[:8]


def train(trainer, tasks, *, steps=4, enabled=True):
    rows = select(tasks, enabled)
    supervise(trainer, rows, steps, lambda t: [(t.prompt, t.expected_output)])


if __name__ == "__main__":
    from paper_runtime import run

    run(train)
