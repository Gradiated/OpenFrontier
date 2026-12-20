from grad.training import supervise


def train(trainer, tasks, *, steps=4, english_only=False):
    selected = [t for t in tasks if not english_only or t.metadata["language"] == "en"]
    supervise(trainer, selected, steps, lambda t: [(t.prompt, t.expected_output)])


def main(runs=None, *, max_tokens=256):
    from runtime import run
    from experiments import variants

    if runs is None:
        runs = {"english": variants["english"], "mixed": variants["mixed"]}
    return run(
        train,
        runs=runs,
        name="aya",
        model="qwen/qwen3.5-2b",
        dataset="multilingual",
        steps=4,
        max_cost_usd=2.0,
        max_tokens=max_tokens,
    )


if __name__ == "__main__":
    main()
