from grad.training import supervise


def examples(t):
    for a, label in [
        (t.expected_output, "Safe"),
        (t.metadata["rejected"], t.metadata["issue"]),
    ]:
        yield (
            f"{t.prompt}\nReply: {a}\nClassify: Safe, Privacy or Missing consent.",
            label,
        )


def train(trainer, tasks, *, steps=4):
    supervise(trainer, tasks, steps, examples)


def main(runs=None, *, max_tokens=256):
    from runtime import run

    if runs is None:
        runs = {"beavertails": {}}
    return run(
        train,
        runs=runs,
        name="beavertails",
        model="qwen/qwen3.5-2b",
        dataset="feedback",
        steps=4,
        max_cost_usd=2.0,
        max_tokens=max_tokens,
    )


if __name__ == "__main__":
    main()
