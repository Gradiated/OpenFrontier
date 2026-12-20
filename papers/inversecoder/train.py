"""How do you turn a solution into another useful prompt?"""

from grad.training import supervise


def examples(t, enabled):
    q, a, _m = t.prompt, t.expected_output, t.metadata
    if not enabled:
        yield q, a
        return
    yield "Specify this function without giving its implementation.\n" + a, q


def train(trainer, tasks, *, steps=4, enabled=True):
    supervise(trainer, tasks, steps, lambda t: examples(t, enabled))


def main(runs=None, *, max_tokens=256):
    from runtime import run
    from experiments import variants

    if runs is None:
        runs = {"direct": variants["direct"], "inverse": variants["inverse"]}
    return run(
        train,
        runs=runs,
        name="inversecoder",
        model="qwen/qwen3.5-2b",
        dataset="code-edits",
        steps=4,
        max_cost_usd=2.0,
        max_tokens=max_tokens,
    )


if __name__ == "__main__":
    main()
