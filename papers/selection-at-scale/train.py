"""Does filtering help as you increase the fraction you keep?"""

from training import supervise


def select(tasks, enabled):
    import random

    fraction = 0.5
    k = max(1, round(len(tasks) * fraction))
    if enabled:
        return sorted(tasks, key=lambda t: t.metadata["score"], reverse=True)[:k]
    return random.Random(11).sample(tasks, k)


def train(trainer, tasks, *, steps=4, enabled=True):
    rows = select(tasks, enabled)
    supervise(trainer, rows, steps, lambda t: [(t.prompt, t.expected_output)])


if __name__ == "__main__":
    from paper_runtime import run

    run(train)
