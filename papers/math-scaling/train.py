from grad.training import supervise


def train(trainer, tasks, *, steps=4, limit=16):
    if len(tasks) < limit:
        raise ValueError("Supply at least as many problems as the largest subset")
    supervise(
        trainer,
        tasks[:limit],
        steps,
        lambda t: [
            (t.prompt, t.metadata["rationale"] + " Answer: " + t.expected_output)
        ],
    )


def main(runs=None, *, max_tokens=256):
    from runtime import run
    from experiments import variants

    if runs is None:
        runs = {"n-4": variants["n-4"], "n-8": variants["n-8"], "n-16": variants["n-16"]}
    return run(
        train,
        runs=runs,
        name="math-scaling",
        model="qwen/qwen3.5-2b",
        dataset="worked-math",
        steps=4,
        max_cost_usd=2.0,
        max_tokens=max_tokens,
    )


if __name__ == "__main__":
    main()
