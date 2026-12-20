from grad.training import supervise


def examples(t):
    yield "Question: " + t.prompt, t.expected_output
    yield "Write a question with this answer: " + t.expected_output, t.prompt


def train(trainer, tasks, *, steps=4):
    supervise(trainer, tasks, steps, examples)


def main(runs=None, *, max_tokens=256):
    from runtime import run

    if runs is None:
        runs = {"flan-collection": {}}
    return run(
        train,
        runs=runs,
        name="flan-collection",
        model="qwen/qwen3.5-2b",
        dataset="instructions",
        steps=4,
        max_cost_usd=2.0,
        max_tokens=max_tokens,
    )


if __name__ == "__main__":
    main()
