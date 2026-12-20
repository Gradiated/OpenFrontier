from grad.training import supervise


def examples(t):
    yield t.prompt, "SEARCH " + t.metadata["query"]
    yield (
        t.prompt + "\nSource: " + t.metadata["document"],
        f'{t.expected_output} [1] "{t.metadata["document"]}"',
    )


def train(trainer, tasks, *, steps=4):
    supervise(trainer, tasks, steps, examples)


def main(runs=None, *, max_tokens=256):
    from runtime import run

    if runs is None:
        runs = {"webgpt": {}}
    return run(
        train,
        runs=runs,
        name="webgpt",
        model="qwen/qwen3.5-2b",
        dataset="search",
        steps=4,
        max_cost_usd=2.0,
        max_tokens=max_tokens,
    )


if __name__ == "__main__":
    main()
