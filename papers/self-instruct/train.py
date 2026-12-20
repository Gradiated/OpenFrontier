from grad.training import DEFAULT_SAMPLING, synthesize


def build(tasks, ask):
    seeds = [t.prompt for t in tasks]
    prompts = ask(
        [
            f"Write one new task that uses the same skill as this example. Return only the new task. Example: {q}"
            for q in seeds
        ],
        0,
    )
    unique = list(
        dict.fromkeys(
            q for q in prompts if q.casefold() not in {s.casefold() for s in seeds}
        )
    )
    if not unique:
        return []
    return zip(unique, ask(unique, 1), strict=True)


def train(trainer, tasks, *, steps=4, sampling=DEFAULT_SAMPLING):
    synthesize(trainer, tasks, steps, sampling, build)


def main(runs=None, *, max_tokens=256):
    from runtime import run

    if runs is None:
        runs = {"self-instruct": {}}
    return run(
        train,
        runs=runs,
        name="self-instruct",
        model="qwen/qwen3.5-2b",
        dataset="instructions",
        steps=4,
        max_cost_usd=2.0,
        max_tokens=max_tokens,
    )


if __name__ == "__main__":
    main()
