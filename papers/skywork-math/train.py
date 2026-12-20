"""What does one more arithmetic subproblem buy?"""

from grad.training import supervise


def examples(t, enabled):
    q, a, m = t.prompt, t.expected_output, t.metadata
    if not enabled:
        yield q, m["rationale"]
        return
    import re

    x, y, z = map(int, re.findall(r"\d+", q))
    yield q, m["rationale"]
    yield (
        q
        + " A second shop has the same stock but sells one fewer. How many pears remain across both shops?",
        m["rationale"] + f" The second has {int(a) + 1}. Combined: {2 * int(a) + 1}.",
    )


def train(trainer, tasks, *, steps=4, enabled=True):
    supervise(trainer, tasks, steps, lambda t: examples(t, enabled))


def main(runs=None, *, max_tokens=256):
    from runtime import run
    from experiments import variants

    if runs is None:
        runs = {"worked": variants["worked"], "compose": variants["compose"]}
    return run(
        train,
        runs=runs,
        name="skywork-math",
        model="qwen/qwen3.5-2b",
        dataset="worked-math",
        steps=4,
        max_cost_usd=2.0,
        max_tokens=max_tokens,
    )


if __name__ == "__main__":
    main()
