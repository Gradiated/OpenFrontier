from grad.training import supervise


def examples(t):
    yield t.prompt, t.expected_output


def train(trainer, tasks, *, steps=4):
    # Use a small set with distinct tasks. Keep the first demonstration per prompt.
    tasks = list({t.prompt: t for t in reversed(tasks)}.values())
    supervise(trainer, tasks, steps, examples)


def main(runs=None, *, max_tokens=256):
    from runtime import run

    if runs is None:
        runs = {"lima": {}}
    return run(
        train,
        runs=runs,
        name="lima",
        model="qwen/qwen3.5-2b",
        dataset="instructions",
        steps=4,
        max_cost_usd=2.0,
        max_tokens=max_tokens,
    )


if __name__ == "__main__":
    main()
