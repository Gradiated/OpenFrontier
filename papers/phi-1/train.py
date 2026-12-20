"""What does a debugging exercise add to a clean solution?"""

from grad.training import supervise


def examples(t, enabled):
    q, a, m = t.prompt, t.expected_output, t.metadata
    if not enabled:
        yield q, a
        return
    yield q, a
    yield (
        "Explain and fix this failed example.\n" + m["before"] + "\n" + m["failure"],
        m["diagnosis"] + "\n" + a,
    )


def train(trainer, tasks, *, steps=4, enabled=True):
    supervise(trainer, tasks, steps, lambda t: examples(t, enabled))


def main(runs=None, *, max_tokens=256):
    from runtime import run
    from experiments import variants

    if runs is None:
        runs = {"direct": variants["direct"], "exercises": variants["exercises"]}
    return run(
        train,
        runs=runs,
        name="phi-1",
        model="qwen/qwen3.5-2b",
        dataset="code-edits",
        steps=4,
        max_cost_usd=2.0,
        max_tokens=max_tokens,
    )


if __name__ == "__main__":
    main()
