from grad.training import supervise


def train(trainer, tasks, *, steps=4, category=None):
    selected = [
        t for t in tasks if category is None or t.metadata["category"] == category
    ]
    supervise(trainer, selected, steps, lambda t: [(t.prompt, t.expected_output)])


def main(runs=None, *, max_tokens=256):
    from runtime import run
    from experiments import variants

    if runs is None:
        runs = {"format": variants["format"], "mixture": variants["mixture"]}
    return run(
        train,
        runs=runs,
        name="tulu",
        model="qwen/qwen3.5-2b",
        dataset="instructions",
        steps=4,
        max_cost_usd=2.0,
        max_tokens=max_tokens,
    )


if __name__ == "__main__":
    main()
