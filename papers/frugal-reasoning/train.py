"""Can easy problems keep the model concise?"""

import grad
from training import DEFAULT_SAMPLING, normalized_ppo, rl


def train(trainer, tasks, *, env, steps=4, sampling=DEFAULT_SAMPLING, enabled=True):
    def objective(groups):
        batch = grad.with_advantages(groups, grad.advantages.GroupStd())
        return batch, normalized_ppo(batch) if batch else None

    if enabled:
        easy = sorted(tasks, key=lambda t: len(t.prompt))[: max(1, len(tasks) // 4)]
        tasks = [x for j, t in enumerate(tasks) for x in (t, easy[j % len(easy)])]
    rl(trainer, env, tasks, steps, sampling, objective)


if __name__ == "__main__":
    from paper_runtime import run

    run(train)
