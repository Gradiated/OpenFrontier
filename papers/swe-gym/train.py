"""Imitate complete repair trajectories or restrict training to accepted fixes."""

import grad
from grad.training import task_batch, update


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


def main(runs=None, *, max_tokens=512):
    from runtime import run
    from experiments import variants

    if runs is None:
        runs = {"all-traces": variants["all-traces"], "successful": variants["successful"]}
    return run(
        train,
        runs=runs,
        name="swe-gym",
        model="qwen/qwen3.5-2b",
        dataset="repo-repair-traces",
        steps=4,
        max_cost_usd=2.0,
        max_tokens=max_tokens,
    )


if __name__ == "__main__":
    main()
