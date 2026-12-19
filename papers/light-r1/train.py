"""Does the order of short and long examples matter?"""

from training import supervise


def examples(t, enabled):
    q, a, m = t.prompt, t.expected_output, t.metadata
    if not enabled:
        yield q, m["rationale"]
        return
    yield q, m["rationale"] if m.get("late") else a


def train(trainer, tasks, *, steps=4, enabled=True):
    from dataclasses import replace

    if enabled:
        tasks = [
            replace(t, metadata={**t.metadata, "late": i >= len(tasks) // 2})
            for i, t in enumerate(tasks)
        ]
    supervise(trainer, tasks, steps, lambda t: examples(t, enabled))


if __name__ == "__main__":
    from paper_runtime import run

    run(train)
