from grad.training import supervise


def examples(t):
    good, bad = t.expected_output, t.metadata["rejected"]
    for a, b, verdict in [(good, bad, "A"), (bad, good, "B")]:
        yield f"{t.prompt}\nA: {a}\nB: {b}\nWhich answer is better?", verdict


def train(trainer, tasks, *, steps=4):
    supervise(trainer, tasks, steps, examples)


def main(runs=None, *, max_tokens=256):
    from runtime import run

    if runs is None:
        runs = {"judgelm": {}}
    return run(
        train,
        runs=runs,
        name="judgelm",
        model="qwen/qwen3.5-2b",
        dataset="preferences",
        steps=4,
        max_cost_usd=2.0,
        max_tokens=max_tokens,
    )


if __name__ == "__main__":
    main()
