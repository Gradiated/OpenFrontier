from grad.training import DEFAULT_SAMPLING, synthesize


def build(tasks, ask):
    harder = ask(
        [
            "Add one testable edge case to this task: "
            + t.prompt
            + "\n"
            + t.metadata["before"]
            for t in tasks
        ],
        0,
    )
    return list(zip(harder, ask(harder, 1), strict=True))


def train(trainer, tasks, *, steps=4, sampling=DEFAULT_SAMPLING):
    synthesize(trainer, tasks, steps, sampling, build)


def main(runs=None, *, max_tokens=256):
    from runtime import run

    if runs is None:
        runs = {"wizardcoder": {}}
    return run(
        train,
        runs=runs,
        name="wizardcoder",
        model="qwen/qwen3.5-2b",
        dataset="code-edits",
        group_size=4,
        steps=4,
        max_cost_usd=2.0,
        max_tokens=max_tokens,
    )


if __name__ == "__main__":
    main()
