"""When is checking the answer just repetition?"""

from grad.training import supervise


def examples(t, enabled):
    q, _a, m = t.prompt, t.expected_output, t.metadata
    if not enabled:
        yield q, m["rationale"] + " Check: " + m["hint"]
        return
    hard = len(q.split()[0]) > 1
    yield q, m["rationale"] + (" Check: " + m["hint"] if hard else "")


def train(trainer, tasks, *, steps=4, enabled=True):
    supervise(trainer, tasks, steps, lambda t: examples(t, enabled))


def main(runs=None, *, max_tokens=256):
    from runtime import run
    from experiments import variants

    if runs is None:
        runs = {"always": variants["always"], "conditional": variants["conditional"]}
    return run(
        train,
        runs=runs,
        name="stop-reflecting",
        model="qwen/qwen3.5-2b",
        dataset="worked-math",
        steps=4,
        max_cost_usd=2.0,
        max_tokens=max_tokens,
    )


if __name__ == "__main__":
    main()
