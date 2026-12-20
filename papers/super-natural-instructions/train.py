from grad.training import supervise


def examples(t):
    category = t.metadata["category"]
    yield (
        f"Definition: Solve this {category} task. Give only the requested output.\nInput: {t.prompt}\nOutput:",
        t.expected_output,
    )


def train(trainer, tasks, *, steps=4):
    supervise(trainer, tasks, steps, examples)


def main(runs=None, *, max_tokens=256):
    from runtime import run

    if runs is None:
        runs = {"super-natural-instructions": {}}
    return run(
        train,
        runs=runs,
        name="super-natural-instructions",
        model="qwen/qwen3.5-2b",
        dataset="instructions",
        steps=4,
        max_cost_usd=2.0,
        max_tokens=max_tokens,
    )


if __name__ == "__main__":
    main()
