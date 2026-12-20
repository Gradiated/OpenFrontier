"""Can a follow-up teach the model to use an earlier answer?"""

import grad
from grad.training import task_batch, update


def conversation(t, enabled):
    q, a = t.prompt, t.expected_output
    messages = [{"role": "user", "content": "Put this inside brackets: " + a}]
    if enabled:
        messages = [
            {"role": "user", "content": q},
            {"role": "assistant", "content": a},
            {"role": "user", "content": "Put your previous reply inside brackets."},
        ]
    messages.append({"role": "assistant", "content": "[" + a + "]"})
    return {"messages": messages, "train_on": "last", "thinking": "off"}


def train(trainer, tasks, *, steps=4, enabled=True):
    for step in range(steps):
        batch = [conversation(t, enabled) for t in task_batch(tasks, step)]
        update(trainer, batch, grad.losses.CrossEntropy())


def main(runs=None, *, max_tokens=256):
    from runtime import run
    from experiments import variants

    if runs is None:
        runs = {"single": variants["single"], "dialogue": variants["dialogue"]}
    return run(
        train,
        runs=runs,
        name="ultrachat",
        model="qwen/qwen3.5-2b",
        dataset="instructions",
        steps=4,
        max_cost_usd=2.0,
        max_tokens=max_tokens,
    )


if __name__ == "__main__":
    main()
