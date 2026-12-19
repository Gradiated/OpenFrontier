"""Can a calculator call learn from the final answer alone?"""

import grad
from training import DEFAULT_SAMPLING, normalized_ppo, rl


def train(trainer, tasks, *, env, steps=4, sampling=DEFAULT_SAMPLING, enabled=True):
    def objective(groups):
        batch = []
        for group in groups:
            valid = [t for t in group if not t.failed]
            if len(valid) < 2:
                continue
            mean = sum(t.reward for t in valid) / len(valid)
            for t in valid:
                if t.reward == mean:
                    continue
                data = grad.Datum.from_trajectory(t, t.reward - mean)
                if enabled:
                    batch.extend(data)
                else:
                    last = data[-1]
                    turns = t.segments[-1].turn_ids
                    final = max(turns)
                    last.weights = [
                        w if turn == final else 0.0
                        for w, turn in zip(last.weights, turns, strict=True)
                    ]
                    batch.append(last)
        return batch, normalized_ppo(batch) if batch else None

    rl(trainer, env, tasks, steps, sampling, objective)


if __name__ == "__main__":
    from paper_runtime import run

    run(train)
