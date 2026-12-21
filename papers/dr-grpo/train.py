"""Change either normalization without touching the training loop."""

import grad

from grad.training import DEFAULT_SAMPLING, normalized_ppo, rollouts, update


DRIVER = "dr-grpo-v1"


def checkpoint(trainer, cursor, total):
    """Checkpoint completed updates only. Synthetic trainers have no state."""
    if hasattr(trainer, "save_state") and trainer.step in {2, 32, total}:
        trainer.save_state(
            f"step-{trainer.step}", metadata={"driver": DRIVER, "cursor": cursor}
        ).result()


def objective(groups, *, max_tokens, standardize=False, fixed_length=True):
    estimator = (
        grad.advantages.GroupStd() if standardize else grad.advantages.GroupMean()
    )
    # Tied groups contribute zero, but still count in the batch mean.
    batch = grad.with_advantages(groups, estimator, skip_zero_var=False)
    if not any(any(d.advantages) for d in batch):
        return [], None
    budget = max_tokens if fixed_length else None
    return batch, normalized_ppo(batch, budget=budget)


def train(
    trainer,
    tasks,
    *,
    env,
    steps=4,
    start=0,
    cursor=0,
    sampling=DEFAULT_SAMPLING,
    standardize=False,
    fixed_length=True,
):
    # A tied batch advances the task cursor without consuming an optimizer step.
    updates = start
    for index in range(cursor, cursor + 4 * (steps - start)):
        groups = rollouts(trainer, env, tasks, sampling, index)
        lengths = {}
        for reward, label in [(1, "correct_tokens"), (0, "incorrect_tokens")]:
            sizes = [
                sum(sum(s.weights) for s in t.segments)
                for group in groups
                for t in group
                if not t.failed and t.reward == reward
            ]
            if sizes:
                lengths[label] = sum(sizes) / len(sizes)
        batch, loss = objective(
            groups,
            max_tokens=sampling.max_tokens,
            standardize=standardize,
            fixed_length=fixed_length,
        )
        if batch:
            update(
                trainer, batch, loss, "rl", reward=grad.mean_reward(groups), **lengths
            )
            updates += 1
            checkpoint(trainer, index + 1, steps)
            if updates == steps:
                return
    if updates < steps:
        raise ValueError(
            "Too few mixed rewards. Check your tasks or increase max_tokens."
        )


def main(runs=None, *, max_tokens=256):
    from runtime import run
    from experiments import fork_files, variants

    if runs is None:
        runs = {"grpo": variants["grpo"], "dr-grpo": variants["dr-grpo"]}
    return run(
        train,
        runs=runs,
        name="dr-grpo",
        checkpoint_driver=DRIVER,
        fork_files=fork_files,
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
