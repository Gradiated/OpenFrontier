from grad.training import supervise


def examples(t):
    draft = t.prompt + "\nDraft: " + t.metadata["rejected"]
    yield draft + "\nIdentify the issue.", t.metadata["issue"]
    yield draft + "\nFix this issue: " + t.metadata["issue"], t.expected_output


def train(trainer, tasks, *, steps=4):
    supervise(trainer, tasks, steps, examples)


def main(runs=None, *, max_tokens=256):
    from runtime import run

    if runs is None:
        runs = {"fine-grained-rlhf": {}}
    return run(
        train,
        runs=runs,
        name="fine-grained-rlhf",
        model="qwen/qwen3.5-2b",
        dataset="feedback",
        steps=4,
        max_cost_usd=2.0,
        max_tokens=max_tokens,
    )


if __name__ == "__main__":
    main()
