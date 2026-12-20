"""What can a model learn from a function besides how to write it?"""

from grad.training import supervise


def examples(t, enabled):
    q, a, m = t.prompt, t.expected_output, t.metadata
    if not enabled:
        yield q, a
        return
    yield q, a
    yield "Describe what this does.\n" + a, q
    yield "Translate to JavaScript.\n" + a, m["javascript"]
    yield q + "\nFix this implementation.\n" + m["before"], a


def train(trainer, tasks, *, steps=4, enabled=True):
    supervise(trainer, tasks, steps, lambda t: examples(t, enabled))


def main(runs=None, *, max_tokens=256):
    from runtime import run
    from experiments import variants

    if runs is None:
        runs = {"direct": variants["direct"], "four-tasks": variants["four-tasks"]}
    return run(
        train,
        runs=runs,
        name="wavecoder",
        model="qwen/qwen3.5-2b",
        dataset="code-edits",
        steps=4,
        max_cost_usd=2.0,
        max_tokens=max_tokens,
    )


if __name__ == "__main__":
    main()
