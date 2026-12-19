"""What does the model learn by agreeing with itself?"""

from statistics import fmean

import grad
from training import DEFAULT_SAMPLING, normalized_ppo, rl


def centered(values):
    mean = fmean(values)
    return [v - mean for v in values]


def credit(group, budget):
    from collections import Counter

    answers = [t.text.rsplit("boxed{", 1)[-1].split("}")[0].strip() for t in group]
    counts = Counter(answers)
    return centered([(counts[a] - 1) / (len(group) - 1) for a in answers])


def train(trainer, tasks, *, env, steps=4, sampling=DEFAULT_SAMPLING, enabled=True):
    def objective(groups):
        batch = []
        for group in groups:
            valid = [t for t in group if not t.failed]
            if len(valid) < 2:
                continue
            advantages = (
                credit(valid, sampling.max_tokens)
                if enabled
                else centered([t.reward for t in valid])
            )
            for t, advantage in zip(valid, advantages, strict=True):
                if advantage:
                    batch.extend(grad.Datum.from_trajectory(t, advantage))
        return batch, normalized_ppo(batch) if batch else None

    rl(trainer, env, tasks, steps, sampling, objective)


if __name__ == "__main__":
    from paper_runtime import run

    run(train)
