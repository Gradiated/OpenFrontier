from grad.training import supervise


def examples(t):
    for template in ("{q}", "Q: {q}\nA:", "What is the answer? {q}"):
        yield template.format(q=t.prompt), t.expected_output


def train(trainer, tasks, *, steps=4):
    supervise(trainer, tasks, steps, examples)


def main(runs=None, *, max_tokens=256):
    from runtime import run

    if runs is None:
        runs = {"t0": {}}
    return run(
        train,
        runs=runs,
        name="t0",
        model="qwen/qwen3.5-2b",
        dataset="instructions",
        steps=4,
        max_cost_usd=2.0,
        max_tokens=max_tokens,
    )


if __name__ == "__main__":
    main()
