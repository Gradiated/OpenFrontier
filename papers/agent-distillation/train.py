"""Does giving the student a first thought help it choose a useful query?"""

from grad.training import supervise


def examples(t, enabled):
    q, a, m = t.prompt, t.expected_output, t.metadata
    if not enabled:
        yield q, m["query"]
        yield q + "\n" + m["document"], a
        return
    yield q + "\nPlan: Look up the named landmark first.", m["query"]
    yield q + "\n" + m["document"], a


def train(trainer, tasks, *, steps=4, enabled=True):
    supervise(trainer, tasks, steps, lambda t: examples(t, enabled))


def main(runs=None, *, max_tokens=256):
    from runtime import run
    from experiments import variants

    if runs is None:
        runs = {"query": variants["query"], "plan": variants["plan"]}
    return run(
        train,
        runs=runs,
        name="agent-distillation",
        model="qwen/qwen3.5-2b",
        dataset="search",
        steps=4,
        max_cost_usd=2.0,
        max_tokens=max_tokens,
    )


if __name__ == "__main__":
    main()
