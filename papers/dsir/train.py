"""Can word counts steer a training set toward a downstream task?"""

from training import supervise


def select(tasks, enabled):
    import math
    import random
    from collections import Counter

    rng = random.Random(11)
    target = Counter(
        "translate the word into spanish write the german word for moon".split()
    )
    source = Counter(w for t in tasks for w in t.prompt.lower().split())
    n = len(source.keys() | target.keys())

    def score(t):
        noise = -math.log(-math.log(rng.random()))
        if not enabled:
            return noise
        return noise + sum(
            math.log((target[w] + 1) / (target.total() + n))
            - math.log((source[w] + 1) / (source.total() + n))
            for w in t.prompt.lower().split()
        )

    return sorted(tasks, key=score, reverse=True)[:8]


def train(trainer, tasks, *, steps=4, enabled=True):
    rows = select(tasks, enabled)
    supervise(trainer, rows, steps, lambda t: [(t.prompt, t.expected_output)])


if __name__ == "__main__":
    from paper_runtime import run

    run(train)
