"""Imitate complete repair trajectories or restrict training to accepted fixes."""

import grad
from training import task_batch, update


def select(tasks, *, successful_only, last_only):
    for task in tasks:
        if successful_only and not task.metadata["passed"]:
            continue
        row = dict(
            messages=task.messages, train_on="last" if last_only else "all_assistant"
        )
        if "tools" in task.metadata:
            row.update(tools=task.metadata["tools"], thinking="off")
        yield row


def train(trainer, tasks, *, steps=4, successful_only=True, last_only=False):
    examples = list(select(tasks, successful_only=successful_only, last_only=last_only))
    if not examples:
        raise ValueError("No verified repairs. Include a passing trace.")
    for step in range(steps):
        update(trainer, task_batch(examples, step), grad.losses.CrossEntropy())


if __name__ == "__main__":
    from paper_runtime import run

    run(train)
