"""How much does a consistent prompt wrapper matter?"""

from grad.training import supervise


def examples(t, enabled):
    q, a, _m = t.prompt, t.expected_output, t.metadata
    if not enabled:
        yield (
            (
                "Instruction: " + q + "\nResponse:"
                if int(t.id) % 2
                else "Q: " + q + "\nA:"
            ),
            a,
        )
        return
    yield "Instruction: " + q + "\nResponse:", a


def train(trainer, tasks, *, steps=4, enabled=True):
    supervise(trainer, tasks, steps, lambda t: examples(t, enabled))


def main(runs=None, *, max_tokens=256):
    from runtime import run
    from experiments import variants

    if runs is None:
        runs = {"mixed": variants["mixed"], "consistent": variants["consistent"]}
    return run(
        train,
        runs=runs,
        name="format-consistency",
        model="qwen/qwen3.5-2b",
        dataset="instructions",
        steps=4,
        max_cost_usd=2.0,
        max_tokens=max_tokens,
    )


if __name__ == "__main__":
    main()
