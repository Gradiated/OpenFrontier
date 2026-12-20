"""Can you hide the answer from a student that learned from a reverse explanation?"""

from grad.training import supervise


def examples(t, enabled):
    q, a, m = t.prompt, t.expected_output, t.metadata
    if not enabled:
        yield q, m["rationale"]
        return
    import re

    x, y, z = map(int, re.findall(r"\d+", q))
    reverse = f"{a} + {z} = {x * y}, and {x * y} / {y} = {x}"
    yield (
        q + "\nReverse check: " + reverse + "\nWrite the forward solution.",
        m["rationale"],
    )
    yield q, m["rationale"]


def train(trainer, tasks, *, steps=4, enabled=True):
    supervise(trainer, tasks, steps, lambda t: examples(t, enabled))


def main(runs=None, *, max_tokens=256):
    from runtime import run
    from experiments import variants

    if runs is None:
        runs = {"worked": variants["worked"], "translate": variants["translate"]}
    return run(
        train,
        runs=runs,
        name="cotranslator",
        model="qwen/qwen3.5-2b",
        dataset="worked-math",
        steps=4,
        max_cost_usd=2.0,
        max_tokens=max_tokens,
    )


if __name__ == "__main__":
    main()
