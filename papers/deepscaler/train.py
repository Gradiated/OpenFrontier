"""Compare rollout length schedules while keeping a single trainer per run."""

import sys
from dataclasses import replace

import grad
from grad.training import DEFAULT_SAMPLING, normalized_ppo, rollouts, update


def budget(step, steps, ceiling, stages):
    if not stages or any(n <= 0 or n > 3 for n in stages):
        raise ValueError("Choose stage sizes in thirds of the maximum, from 1 to 3")
    stage = stages[min(len(stages) - 1, step * len(stages) // steps)]
    return max(1, ceiling * stage // 3)


def train(trainer, tasks, *, env, steps=6, sampling=DEFAULT_SAMPLING, stages=(1, 2, 3)):
    updates = 0
    for i in range(steps):
        cap = budget(i, steps, sampling.max_tokens, stages)
        groups = rollouts(trainer, env, tasks, replace(sampling, max_tokens=cap), i)
        batch = grad.with_advantages(groups, grad.advantages.GroupStd())
        answers = [t for g in groups for t in g if not t.failed]
        if not batch:
            capped = sum(t.finish_reason == "length" for t in answers)
            print(
                f"Batch {i + 1}: no mixed rewards ({capped}/{len(answers)} hit {cap} tokens)",
                file=sys.stderr,
            )
            continue
        update(
            trainer,
            batch,
            normalized_ppo(batch),
            "rl",
            reward=grad.mean_reward(groups),
            rollout_budget=cap,
            truncation_rate=sum(t.finish_reason == "length" for t in answers)
            / len(answers),
            sampled_tokens=sum(sum(s.weights) for t in answers for s in t.segments),
        )
        updates += 1
    if not updates:
        raise ValueError("No mixed rewards. Check the problems or raise max_tokens.")


def main(runs=None, *, max_tokens=384):
    from runtime import run
    from experiments import variants

    if runs is None:
        runs = {"fixed": variants["fixed"], "progressive": variants["progressive"]}
    return run(
        train,
        runs=runs,
        name="deepscaler",
        model="qwen/qwen3.5-2b",
        dataset="math-reasoning",
        environment="math-reasoning",
        group_size=4,
        steps=6,
        max_cost_usd=2.0,
        max_tokens=max_tokens,
    )


if __name__ == "__main__":
    main()
