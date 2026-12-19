"""What does a near-duplicate cost under a fixed data budget?"""

from training import supervise


def select(tasks, enabled):
    from dataclasses import replace

    pool = [item for t in tasks for item in (t, replace(t, prompt=t.prompt + "!"))]
    if not enabled:
        return pool[:8]
    unique = {}
    for t in pool:
        unique.setdefault(t.prompt.lower().rstrip(".!? "), t)
    return list(unique.values())[:8]


def train(trainer, tasks, *, steps=4, enabled=True):
    rows = select(tasks, enabled)
    supervise(trainer, rows, steps, lambda t: [(t.prompt, t.expected_output)])


if __name__ == "__main__":
    from paper_runtime import run

    run(train)
