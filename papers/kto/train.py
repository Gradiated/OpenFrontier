from grad.training import preferences


def objective(total, mean, ratios):
    """Columns are chosen, rejected. Ratios are log policy minus log reference."""
    # Use the detached, nonnegative batch KL proxy from this balanced set.
    baseline = ratios.detach().mean().clamp_min(0)
    gains = (0.1 * (ratios[:, 0] - baseline)).sigmoid()
    losses = (0.1 * (baseline - ratios[:, 1])).sigmoid()
    return 1 - (gains + losses) / 2


def train(trainer, tasks, *, steps=4):
    preferences(trainer, tasks, steps, objective, reference=True)


def main(runs=None, *, max_tokens=256):
    from runtime import run

    if runs is None:
        runs = {"kto": {}}
    return run(
        train,
        runs=runs,
        name="kto",
        model="qwen/qwen3.5-2b",
        dataset="preferences",
        steps=4,
        max_cost_usd=2.0,
        max_tokens=max_tokens,
    )


if __name__ == "__main__":
    main()
