"""Can the next batch target the edge of current ability?"""

import grad
from grad.training import DEFAULT_SAMPLING, normalized_ppo, task_batch, update


def train(trainer, tasks, *, env, steps=4, sampling=DEFAULT_SAMPLING, enabled=True):
    updates = 0
    for i in range(steps):
        rows = task_batch(tasks, i)
        cap = sampling.max_tokens
        count = sampling.group_size
        temperature = 1.0
        if enabled:
            from statistics import fmean

            pilot = env.rollout_groups(
                trainer,
                tasks=rows,
                group_size=count,
                max_tokens=cap,
                temperature=temperature,
                thinking="off",
                seed=sampling.seed + 800 + i,
            )
            rates = [
                (row, fmean(t.reward for t in group if not t.failed))
                for row, group in zip(rows, pilot, strict=True)
                if any(not t.failed for t in group)
            ]
            if not rates:
                continue
            ability = fmean(v for _, v in rates)
            rows = [
                row for row, _ in sorted(rates, key=lambda x: abs(x[1] - ability))[:2]
            ]
        groups = env.rollout_groups(
            trainer,
            tasks=rows,
            group_size=count,
            max_tokens=cap,
            temperature=temperature,
            thinking="off",
            seed=sampling.seed + i,
        )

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


def main(runs=None, *, max_tokens=256):
    from runtime import run
    from experiments import variants

    if runs is None:
        runs = {"fixed": variants["fixed"], "match": variants["match"]}
    return run(
        train,
        runs=runs,
        name="cdas",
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
