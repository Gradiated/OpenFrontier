"""Which of the model’s own solutions should it imitate?"""

from training import DEFAULT_SAMPLING, self_train


def train(trainer, tasks, *, env, steps=4, sampling=DEFAULT_SAMPLING, enabled=True):
    def select(group):
        correct = [t for t in group if t.reward == 1]
        if not correct:
            return []
        if not enabled:
            return correct[:1]
        return [min(correct, key=lambda t: sum(sum(s.weights) for s in t.segments))]

    self_train(trainer, env, tasks, steps, sampling, select)


if __name__ == "__main__":
    from paper_runtime import run

    run(train)
