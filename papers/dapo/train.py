import grad

from grad.training import DEFAULT_SAMPLING, rl


def objective(groups):
    batch = grad.with_advantages(groups, grad.advantages.GroupStd())
    return batch, grad.losses.PPO(clip_low=0.2, clip_high=0.28) if batch else None


def train(trainer, tasks, *, steps=4, env, sampling=DEFAULT_SAMPLING):
    rl(
        trainer,
        env,
        tasks,
        steps,
        sampling,
        objective,
        dynamic=True,
        updates_per_batch=2,
    )


def main(runs=None, *, max_tokens=256):
    from runtime import run

    if runs is None:
        runs = {"dapo": {}}
    return run(
        train,
        runs=runs,
        name="dapo",
        model="qwen/qwen3.5-2b",
        dataset="math-reasoning",
        environment="math-reasoning",
        group_size=4,
        steps=4,
        max_cost_usd=2.0,
        max_tokens=max_tokens,
    )


if __name__ == "__main__":
    main()
