"""Could the model’s own response length guide the next update?"""

import grad
from training import DEFAULT_SAMPLING, normalized_ppo, task_batch, update


def train(trainer, tasks, *, env, steps=4, sampling=DEFAULT_SAMPLING, enabled=True):
    updates = 0
    for i in range(steps):
        rows = task_batch(tasks, i)
        cap = sampling.max_tokens
        count = sampling.group_size
        temperature = 1.0

        groups = env.rollout_groups(
            trainer,
            tasks=rows,
            group_size=count,
            max_tokens=cap,
            temperature=temperature,
            thinking="off",
            seed=sampling.seed + i,
        )
        if enabled:

            def length(group):
                valid = [
                    sum(sum(s.weights) for s in t.segments)
                    for t in group
                    if not t.failed
                ]
                return sum(valid) / len(valid) if valid else float("inf")

            groups = sorted(groups, key=length)[: max(1, len(groups) // 2)]
        batch = grad.with_advantages(groups, grad.advantages.GroupStd())
        if batch:
            update(
                trainer,
                batch,
                normalized_ppo(batch),
                "rl",
                reward=grad.mean_reward(groups),
                rollout_budget=cap,
            )
            updates += 1
    if not updates:
        raise ValueError(
            "No learning signal. Review the sampled groups and generation budget."
        )


if __name__ == "__main__":
    from paper_runtime import run

    run(train)
