from grad.training import supervise


def examples(t):
    good, bad = t.expected_output, t.metadata["rejected"]
    for first, second, answer in [(good, bad, "1"), (bad, good, "2")]:
        yield (
            f"{t.prompt}\n1. {first}\n2. {second}\nWhich summary is more faithful?",
            answer,
        )


def train(trainer, tasks, *, steps=4):
    supervise(trainer, tasks, steps, examples)


def main(runs=None, *, max_tokens=256):
    from runtime import run

    if runs is None:
        runs = {"summarize-feedback": {}}
    return run(
        train,
        runs=runs,
        name="summarize-feedback",
        model="qwen/qwen3.5-2b",
        dataset="summaries",
        steps=4,
        max_cost_usd=2.0,
        max_tokens=max_tokens,
    )


if __name__ == "__main__":
    main()
