"""How do you teach a model to remember a style request two turns later?"""

import grad
from grad.training import task_batch, update


def conversation(t, enabled):
    q, a = t.prompt, t.expected_output
    rule = "Enclose every reply in square brackets. "
    messages = [
        {"role": "user", "content": rule + "Say hello."},
        {"role": "assistant", "content": "[hello]"},
        {"role": "user", "content": (rule if enabled else "") + q},
        {"role": "assistant", "content": "[" + a + "]"},
    ]
    return {"messages": messages, "train_on": "last", "thinking": "off"}


def train(trainer, tasks, *, steps=4, enabled=True):
    for step in range(steps):
        batch = [conversation(t, enabled) for t in task_batch(tasks, step)]
        update(trainer, batch, grad.losses.CrossEntropy())


def main(runs=None, *, max_tokens=256):
    from runtime import run
    from experiments import variants

    if runs is None:
        runs = {"first-turn": variants["first-turn"], "repeat": variants["repeat"]}
    return run(
        train,
        runs=runs,
        name="llama-2",
        model="qwen/qwen3.5-2b",
        dataset="instructions",
        steps=4,
        max_cost_usd=2.0,
        max_tokens=max_tokens,
    )


if __name__ == "__main__":
    main()
