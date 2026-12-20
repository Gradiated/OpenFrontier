from grad.training import DEFAULT_SAMPLING, synthesize


def build(tasks, ask):
    evolved = ask(
        [
            f"Make this task harder by adding a constraint. Keep it answerable. Return the revised task alone: {t.prompt}"
            for t in tasks
        ],
        0,
    )
    return zip(evolved, ask(evolved, 1), strict=True)


def train(trainer, tasks, *, steps=4, sampling=DEFAULT_SAMPLING):
    synthesize(trainer, tasks, steps, sampling, build)


def main(runs=None, *, max_tokens=256):
    from runtime import run

    if runs is None:
        runs = {"wizardlm": {}}
    return run(
        train,
        runs=runs,
        name="wizardlm",
        model="qwen/qwen3.5-2b",
        dataset="instructions",
        steps=4,
        max_cost_usd=2.0,
        max_tokens=max_tokens,
    )


if __name__ == "__main__":
    main()
