from grad.training import supervise


def examples(t):
    yield t.prompt, t.expected_output
    yield (
        t.prompt + " Explain your reasoning.",
        t.metadata["rationale"] + " Answer: " + t.expected_output,
    )


def train(trainer, tasks, *, steps=4):
    supervise(trainer, tasks, steps, examples)


def main(runs=None, *, max_tokens=256):
    from runtime import run

    if runs is None:
        runs = {"flan-t5": {}}
    return run(
        train,
        runs=runs,
        name="flan-t5",
        model="qwen/qwen3.5-2b",
        dataset="worked-math",
        steps=4,
        max_cost_usd=2.0,
        max_tokens=max_tokens,
    )


if __name__ == "__main__":
    main()
