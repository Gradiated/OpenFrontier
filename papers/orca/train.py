from grad.training import supervise


def examples(t):
    yield (
        "Explain each step to a student. " + t.prompt,
        t.metadata["rationale"] + " Therefore " + t.expected_output + ".",
    )


def train(trainer, tasks, *, steps=4):
    supervise(trainer, tasks, steps, examples)


def main(runs=None, *, max_tokens=256):
    from runtime import run

    if runs is None:
        runs = {"orca": {}}
    return run(
        train,
        runs=runs,
        name="orca",
        model="qwen/qwen3.5-2b",
        dataset="worked-math",
        steps=4,
        max_cost_usd=2.0,
        max_tokens=max_tokens,
    )


if __name__ == "__main__":
    main()
