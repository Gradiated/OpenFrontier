"""Can the best draft make a second attempt better?"""

import grad
from training import DEFAULT_SAMPLING, normalized_ppo, task_batch, update


def train(trainer, tasks, *, env, steps=4, sampling=DEFAULT_SAMPLING, enabled=True):
    updates = 0
    for i in range(steps):
        rows = task_batch(tasks, i)
        cap = sampling.max_tokens
        count = sampling.group_size
        temperature = 1.0
        if enabled:
            from dataclasses import replace

            drafts = env.rollout_groups(
                trainer,
                tasks=rows,
                group_size=count,
                max_tokens=cap,
                temperature=1.0,
                thinking="off",
                seed=sampling.seed + i + 100,
            )
            revised = []
            for task, g in zip(rows, drafts, strict=True):
                best = max(
                    (t for t in g if not t.failed), key=lambda t: t.reward, default=None
                )
                if best:
                    revised.append(
                        replace(
                            task,
                            prompt=task.prompt
                            + "\nFirst answer: "
                            + best.text
                            + "\nCheck it and solve again.",
                        )
                    )
            if not revised:
                continue
            rows = revised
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


if __name__ == "__main__":
    from paper_runtime import run

    run(train)
