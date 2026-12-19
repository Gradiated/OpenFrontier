"""Can an unsuccessful search still make a useful first move?"""

from statistics import fmean

import grad
from training import DEFAULT_SAMPLING, normalized_ppo, rl


def centered(values):
    mean = fmean(values)
    return [v - mean for v in values]


def credit(group, budget):
    rewards = [t.reward for t in group]
    values = []
    for t, r in zip(group, rewards):
        query = next((m["content"] for m in t.messages if m["role"] == "assistant"), "")
        words = set(query.lower().split()) - {"search"}
        prompt = next(m["content"] for m in t.messages if m["role"] == "user")
        gold = set(prompt.lower().rstrip("?").split()) - {"who", "the"}
        values.append(r + 0.25 * len(words & gold) / max(1, len(gold)))
    return centered(values)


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
