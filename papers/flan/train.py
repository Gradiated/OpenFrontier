from grad.training import supervise


def examples(t):
    yield "Follow this instruction: " + t.prompt, t.expected_output
    yield "Task: " + t.prompt + "\nYour answer:", t.expected_output


def train(trainer, tasks, *, steps=4):
    supervise(trainer, tasks, steps, examples)


def main(runs=None, *, max_tokens=256):
    from runtime import run

    if runs is None:
        runs = {"flan": {}}
    return run(
        train,
        runs=runs,
        name="flan",
        model="qwen/qwen3.5-2b",
        dataset="instructions",
        steps=4,
        max_cost_usd=2.0,
        max_tokens=max_tokens,
    )


if __name__ == "__main__":
    main()
