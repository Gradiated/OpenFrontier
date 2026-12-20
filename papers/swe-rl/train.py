"""How much credit should a nearly correct patch earn?"""

import grad
from grad.training import DEFAULT_SAMPLING, normalized_ppo, task_batch, update


def train(trainer, tasks, *, env, steps=4, sampling=DEFAULT_SAMPLING, enabled=True):
    updates = 0
    for i in range(steps):
        rows = task_batch(tasks, i)
        cap = sampling.max_tokens
        count = sampling.group_size
        temperature = 1.0
        from dataclasses import replace

        rows = [
            replace(t, prompt=t.prompt + "\nContinue: " + t.metadata["before"])
            for t in rows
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
        if enabled:
            from difflib import SequenceMatcher

            for task, g in zip(rows, groups, strict=True):
                for t in g:
                    if not t.failed:
                        t.reward = SequenceMatcher(
                            None, t.text.strip(), task.expected_output
                        ).ratio()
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
        runs = {"exact": variants["exact"], "similarity": variants["similarity"]}
    return run(
        train,
        runs=runs,
        name="swe-rl",
        model="qwen/qwen3.5-2b",
        dataset="code-edits",
        environment="code-edits",
        group_size=4,
        steps=4,
        max_cost_usd=2.0,
        max_tokens=max_tokens,
    )


if __name__ == "__main__":
    main()
