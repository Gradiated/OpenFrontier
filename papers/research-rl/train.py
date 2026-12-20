import grad

from grad.training import DEFAULT_SAMPLING, rl


def objective(groups):
    for group in groups:
        for t in group:
            actions = [m["content"] for m in t.messages if m["role"] == "assistant"]
            if not t.failed and actions:
                t.reward = 0.9 * t.reward + 0.1 * actions[0].startswith("SEARCH ")
    return grad.with_advantages(groups, grad.advantages.GroupStd()), grad.losses.PPO()


def train(trainer, tasks, *, env, steps=4, sampling=DEFAULT_SAMPLING):
    rl(trainer, env, tasks, steps, sampling, objective)


def main(runs=None, *, max_tokens=256):
    from runtime import run

    if runs is None:
        runs = {"research-rl": {}}
    return run(
        train,
        runs=runs,
        name="research-rl",
        model="qwen/qwen3.5-2b",
        dataset="search",
        environment="search",
        group_size=4,
        steps=4,
        max_cost_usd=2.0,
        max_tokens=max_tokens,
    )


if __name__ == "__main__":
    main()
