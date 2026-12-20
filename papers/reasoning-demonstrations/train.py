"""How few worked examples can teach the form of a proof check?"""

from grad.training import supervise


def examples(t):
    q, a, m = t.prompt, t.expected_output, t.metadata
    import re

    x, y, z = map(int, re.findall(r"\d+", q))
    yield q, m["rationale"] + f" Check: {a} + {z} = {x * y}."


def train(trainer, tasks, *, steps=4, enabled=True):
    if enabled:
        tasks = tasks[-4:]
    supervise(trainer, tasks, steps, examples)


def main(runs=None, *, max_tokens=256):
    from runtime import run
    from experiments import variants

    if runs is None:
        runs = {"full": variants["full"], "few": variants["few"]}
    return run(
        train,
        runs=runs,
        name="reasoning-demonstrations",
        model="qwen/qwen3.5-2b",
        dataset="worked-math",
        steps=4,
        max_cost_usd=2.0,
        max_tokens=max_tokens,
    )


if __name__ == "__main__":
    main()
