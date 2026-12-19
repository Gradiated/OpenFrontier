"""How much does increasing the number of distinct requests help?"""

from training import supervise


def train(trainer, tasks, *, steps=4, enabled=True):
    if enabled:
        tasks = tasks[: max(1, len(tasks) // 4)]
    supervise(trainer, tasks, steps, lambda t: [(t.prompt, t.expected_output)])


if __name__ == "__main__":
    from paper_runtime import run

    run(train)
