"""Can sorting by length beat a random sample?"""

from training import supervise


def select(tasks, enabled):
    import random

    k = min(8, len(tasks))
    if enabled:
        return sorted(
            tasks,
            key=lambda t: len((t.prompt + " " + t.expected_output).split()),
            reverse=True,
        )[:k]
    return random.Random(11).sample(tasks, k)


def train(trainer, tasks, *, steps=4, enabled=True):
    rows = select(tasks, enabled)
    supervise(trainer, rows, steps, lambda t: [(t.prompt, t.expected_output)])


if __name__ == "__main__":
    from paper_runtime import run

    run(train)
