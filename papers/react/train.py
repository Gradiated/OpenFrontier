"""Fit successful action sequences with or without the accompanying explanation."""

import grad
from training import demonstrations, task_batch, tool_chat, update

OFFLINE_TRACES = True


def train(trainer, tasks, *, env, steps=4, explain=True, last_only=False):
    examples = [
        tool_chat(env, task, trace, explain=explain, last_only=last_only)
        for task, trace in demonstrations(env, tasks)
        if trace["passed"]
    ]
    if not examples:
        raise ValueError("ReAct needs at least one successful demonstration")
    for step in range(steps):
        update(trainer, task_batch(examples, step), grad.losses.CrossEntropy())


if __name__ == "__main__":
    from paper_runtime import run

    run(train)
