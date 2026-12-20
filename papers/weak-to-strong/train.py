from grad.training import supervise


def train(trainer, tasks, *, steps=4, weak=True):
    def examples(t):
        a, b = t.expected_output, t.metadata["rejected"]
        first = len(a) <= len(b) if weak else True
        for x, y, label in [(a, b, first), (b, a, not first)]:
            yield (
                f"{t.prompt}\nA: {x}\nB: {y}\nPick the better answer.",
                "A" if label else "B",
            )

    supervise(trainer, tasks, steps, examples)


def main(runs=None, *, max_tokens=256):
    from runtime import run
    from experiments import variants

    if runs is None:
        runs = {"weak": variants["weak"], "clean": variants["clean"]}
    return run(
        train,
        runs=runs,
        name="weak-to-strong",
        model="qwen/qwen3.5-2b",
        dataset="preferences",
        steps=4,
        max_cost_usd=2.0,
        max_tokens=max_tokens,
    )


if __name__ == "__main__":
    main()
