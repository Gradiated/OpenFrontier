from grad.training import preferences


def objective(total, mean, ratios):
    """Columns are chosen, rejected. Ratios are log policy minus log reference."""
    tau = 0.1
    target = 1 / (2 * tau)
    return (ratios[:, 0] - ratios[:, 1] - target).square()


def train(trainer, tasks, *, steps=4):
    preferences(trainer, tasks, steps, objective, reference=True)


def main(runs=None, *, max_tokens=256):
    from runtime import run

    if runs is None:
        runs = {"ipo": {}}
    return run(
        train,
        runs=runs,
        name="ipo",
        model="qwen/qwen3.5-2b",
        dataset="preferences",
        steps=4,
        max_cost_usd=2.0,
        max_tokens=max_tokens,
    )


if __name__ == "__main__":
    main()
