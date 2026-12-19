"""What if the student sees a strong example again immediately?"""

from training import supervise


def examples(t, enabled):
    q, _a, m = t.prompt, t.expected_output, t.metadata
    if not enabled:
        yield q, m["rationale"]
        return
    yield q, m["rationale"]


def train(trainer, tasks, *, steps=4, enabled=True):
    if enabled:
        tasks = [
            t
            for start in range(0, len(tasks), 4)
            for _ in range(2)
            for t in tasks[start : start + 4]
        ]
    supervise(trainer, tasks, steps, lambda t: examples(t, enabled))


if __name__ == "__main__":
    from paper_runtime import run

    run(train)
