"""Can the prompt request a compressed derivation?"""

from grad.training import supervise


def examples(t, enabled):
    q, _a, m = t.prompt, t.expected_output, t.metadata
    if not enabled:
        yield q, m["rationale"]
        return
    import re

    tokens = re.findall(r"\d+|[=×−]", m["rationale"])
    yield q + " [full]", m["rationale"]
    yield q + " [compact]", " ".join(tokens)


def train(trainer, tasks, *, steps=4, enabled=True):
    supervise(trainer, tasks, steps, lambda t: examples(t, enabled))


def main(runs=None, *, max_tokens=256):
    from runtime import run
    from experiments import variants

    if runs is None:
        runs = {"worked": variants["worked"], "controlled": variants["controlled"]}
    return run(
        train,
        runs=runs,
        name="tokenskip",
        model="qwen/qwen3.5-2b",
        dataset="worked-math",
        steps=4,
        max_cost_usd=2.0,
        max_tokens=max_tokens,
    )


if __name__ == "__main__":
    main()
