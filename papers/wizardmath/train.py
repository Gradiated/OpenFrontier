from grad.training import DEFAULT_SAMPLING, synthesize


def build(tasks, ask):
    harder = ask(
        [
            f"Rewrite this as a two-step word problem with a unique numerical answer. Return only the question: {t.prompt}"
            for t in tasks
        ],
        0,
    )
    solutions = ask(
        [q + " Show your arithmetic and put the answer in a box." for q in harder], 1
    )
    return zip(harder, solutions, strict=True)


def train(trainer, tasks, *, steps=4, sampling=DEFAULT_SAMPLING):
    synthesize(trainer, tasks, steps, sampling, build)


def main(runs=None, *, max_tokens=256):
    from runtime import run

    if runs is None:
        runs = {"wizardmath": {}}
    return run(
        train,
        runs=runs,
        name="wizardmath",
        model="qwen/qwen3.5-2b",
        dataset="math-reasoning",
        steps=4,
        max_cost_usd=2.0,
        max_tokens=max_tokens,
    )


if __name__ == "__main__":
    main()
