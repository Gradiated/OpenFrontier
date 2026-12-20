"""Fit the same successful tool calls, with or without their explanations."""

import grad
from grad.training import task_batch, update


def example(task, *, explain, last_only):
    messages = [
        {**m, "content": ""}
        if not explain and m.get("tool_calls") and m["role"] == "assistant"
        else m
        for m in task.messages
    ]
    return dict(
        messages=messages,
        tools=task.metadata["tools"],
        train_on="last" if last_only else "all_assistant",
        thinking="off",
    )


def train(trainer, tasks, *, steps=4, explain=True, last_only=False):
    examples = [
        example(t, explain=explain, last_only=last_only)
        for t in tasks
        if t.metadata["passed"]
    ]
    if not examples:
        raise ValueError("ReAct needs at least one successful demonstration")
    for step in range(steps):
        update(trainer, task_batch(examples, step), grad.losses.CrossEntropy())


def main(runs=None, *, max_tokens=512):
    from runtime import run
    from experiments import variants

    if runs is None:
        runs = {"actions": variants["actions"], "react": variants["react"]}
    return run(
        train,
        runs=runs,
        name="react",
        model="qwen/qwen3.5-2b",
        dataset="evidence-search-traces",
        steps=4,
        max_cost_usd=2.0,
        max_tokens=max_tokens,
    )


if __name__ == "__main__":
    main()
